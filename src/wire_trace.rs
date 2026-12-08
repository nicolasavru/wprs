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

//! Self-describing binary wire-stream trace format (`.wprst`), asynchronous
//! opt-in recorder for `wprsc`, offline lockstep replayer, and real-session
//! codec / tile-cache A/B re-encoding simulator.
//!
//! All serialization, parsing, recording, and replay logic in this module is
//! safe Rust (zero `unsafe`).

use std::collections::HashMap;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::BufWriter;
use std::io::Cursor;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use crossbeam_channel::TrySendError;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;

use crate::buffer_pointer::BufferPointer;
use crate::control_server::BuildInfo;
use crate::control_server::ClientTileCacheSummary;
use crate::control_server::WireRecordStatus;
use crate::filtering;
use crate::filtering::ClientTileCache;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::CompressionMode;
#[cfg(feature = "av1")]
use crate::serialization::VideoCodec;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::Framed;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::VideoFrame;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::default_worker_count;
use crate::vec4u8::Vec4u8;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::Av1Decoder;

/// 8-byte file magic identifying a `.wprst` wire-stream trace file.
pub const WIRE_TRACE_MAGIC: [u8; 8] = *b"WPRSTRC\0";

/// Current binary format version of `.wprst` wire traces.
pub const WIRE_TRACE_VERSION: u32 = 1;

/// Maximum UTF-8 byte length of any length-prefixed header string.
pub const MAX_HEADER_STRING_BYTES: usize = 256;

/// Maximum allowed byte length of a single trace record payload (`128 MiB`).
pub const MAX_RECORD_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;

/// Bounded queue capacity between `wprsc-decode` and the `"wprsc-wire-rec"`
/// background disk-writer thread.
const RECORDER_CHANNEL_CAPACITY: usize = 64;

/// `BufWriter` buffer capacity (`256 KiB`) for `"wprsc-wire-rec"`.
const RECORDER_BUF_CAPACITY: usize = 256 * 1024;

/// Record kind discriminator stored as the first byte of every trace record.
#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum RecordKind {
    TileFrame = 1,
    VideoFrame = 2,
    SurfaceSeed = 3,
    ResetTileCache = 4,
    SurfaceDestroyed = 5,
}

/// Self-describing header written once at the beginning of a `.wprst` file.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct WireTraceHeader {
    pub version: u32,
    pub flags: u32,
    pub start_unix_ns: u64,
    pub tile_cache_l1_bytes: u64,
    pub tile_cache_l2_config: TileCacheConfig,
    pub schema_hash: String,
    pub build_version: String,
    pub simd_tier: String,
}

/// JSON-serializable summary view of [`WireTraceHeader`].
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct WireTraceHeaderSummary {
    pub version: u32,
    pub flags: u32,
    pub start_unix_ns: u64,
    pub tile_cache_l1_bytes: u64,
    pub tile_cache_l2_budget_bytes: u32,
    pub tile_cache_l2_max_slots: u32,
    pub schema_hash: String,
    pub build_version: String,
    pub simd_tier: String,
}

impl From<&WireTraceHeader> for WireTraceHeaderSummary {
    fn from(header: &WireTraceHeader) -> Self {
        Self {
            version: header.version,
            flags: header.flags,
            start_unix_ns: header.start_unix_ns,
            tile_cache_l1_bytes: header.tile_cache_l1_bytes,
            tile_cache_l2_budget_bytes: header.tile_cache_l2_config.l2_budget_bytes,
            tile_cache_l2_max_slots: header.tile_cache_l2_config.max_slots,
            schema_hash: header.schema_hash.clone(),
            build_version: header.build_version.clone(),
            simd_tier: header.simd_tier.clone(),
        }
    }
}

fn write_header_string<W: Write>(writer: &mut W, label: &str, value: &str) -> Result<u64> {
    if value.len() > MAX_HEADER_STRING_BYTES {
        bail!(
            "Wire trace header string {label} length {} exceeds limit {MAX_HEADER_STRING_BYTES}.",
            value.len()
        );
    }
    let len = u16::try_from(value.len()).expect("checked <= MAX_HEADER_STRING_BYTES");
    writer.write_all(&len.to_le_bytes()).location(loc!())?;
    writer.write_all(value.as_bytes()).location(loc!())?;
    Ok(2 + value.len() as u64)
}

fn read_header_string<R: Read>(reader: &mut R, label: &str) -> Result<String> {
    let mut len_buf = [0u8; 2];
    reader.read_exact(&mut len_buf).with_context(loc!(), || {
        format!("Truncated wire trace header while reading {label} length.")
    })?;
    let len = u16::from_le_bytes(len_buf) as usize;
    if len > MAX_HEADER_STRING_BYTES {
        bail!(
            "Wire trace header string {label} length {len} exceeds limit {MAX_HEADER_STRING_BYTES}."
        );
    }
    let mut bytes = vec![0u8; len];
    reader.read_exact(&mut bytes).with_context(loc!(), || {
        format!("Truncated wire trace header while reading {label} bytes.")
    })?;
    String::from_utf8(bytes).with_context(loc!(), || {
        format!("Invalid UTF-8 in wire trace header field {label}.")
    })
}

impl WireTraceHeader {
    /// Builds a version-1 trace header populated from the running process's
    /// [`BuildInfo`] and wall-clock UNIX timestamp.
    pub fn for_current_process(
        tile_cache_l1_bytes: u64,
        tile_cache_l2_config: TileCacheConfig,
    ) -> Self {
        let build = BuildInfo::current();
        let start_unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
        Self {
            version: WIRE_TRACE_VERSION,
            flags: 0,
            start_unix_ns,
            tile_cache_l1_bytes,
            tile_cache_l2_config,
            schema_hash: build.schema_hash,
            build_version: build.version,
            simd_tier: build.simd_tier,
        }
    }

    /// Serializes the trace header in little-endian `.wprst` format, returning
    /// the exact number of bytes written.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<u64> {
        if self.version != WIRE_TRACE_VERSION {
            bail!(
                "Unsupported wire trace version {} (expected {WIRE_TRACE_VERSION}).",
                self.version
            );
        }
        if self.flags != 0 {
            bail!("Unsupported non-zero wire trace flags {:#x}.", self.flags);
        }
        self.tile_cache_l2_config.validate().location(loc!())?;

        let mut written = 0u64;
        writer.write_all(&WIRE_TRACE_MAGIC).location(loc!())?;
        written += WIRE_TRACE_MAGIC.len() as u64;
        writer
            .write_all(&self.version.to_le_bytes())
            .location(loc!())?;
        written += 4;
        writer
            .write_all(&self.flags.to_le_bytes())
            .location(loc!())?;
        written += 4;
        writer
            .write_all(&self.start_unix_ns.to_le_bytes())
            .location(loc!())?;
        written += 8;
        writer
            .write_all(&self.tile_cache_l1_bytes.to_le_bytes())
            .location(loc!())?;
        written += 8;

        let mut cfg_bytes = [0u8; TileCacheConfig::WIRE_LEN];
        let mut cfg_slice = &mut cfg_bytes[..];
        self.tile_cache_l2_config.put_to(&mut cfg_slice);
        writer.write_all(&cfg_bytes).location(loc!())?;
        written += TileCacheConfig::WIRE_LEN as u64;

        written += write_header_string(writer, "schema_hash", &self.schema_hash)?;
        written += write_header_string(writer, "build_version", &self.build_version)?;
        written += write_header_string(writer, "simd_tier", &self.simd_tier)?;
        Ok(written)
    }

    /// Parses and validates a `.wprst` trace header from `reader`.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .context(loc!(), "Truncated wire trace header (missing magic).")?;
        if magic != WIRE_TRACE_MAGIC {
            bail!("Invalid wire trace magic {magic:?} (expected {WIRE_TRACE_MAGIC:?}).");
        }

        let mut fixed = [0u8; 4 + 4 + 8 + 8 + TileCacheConfig::WIRE_LEN];
        reader
            .read_exact(&mut fixed)
            .context(loc!(), "Truncated wire trace header fixed fields.")?;
        let version = u32::from_le_bytes(fixed[0..4].try_into().unwrap());
        if version != WIRE_TRACE_VERSION {
            bail!("Unsupported wire trace version {version} (supported: {WIRE_TRACE_VERSION}).");
        }
        let flags = u32::from_le_bytes(fixed[4..8].try_into().unwrap());
        if flags != 0 {
            bail!("Unsupported non-zero wire trace header flags {flags:#x}.");
        }
        let start_unix_ns = u64::from_le_bytes(fixed[8..16].try_into().unwrap());
        let tile_cache_l1_bytes = u64::from_le_bytes(fixed[16..24].try_into().unwrap());
        let mut cfg_slice = &fixed[24..24 + TileCacheConfig::WIRE_LEN];
        let tile_cache_l2_config = TileCacheConfig::get_from(&mut cfg_slice).location(loc!())?;

        let schema_hash = read_header_string(reader, "schema_hash")?;
        let build_version = read_header_string(reader, "build_version")?;
        let simd_tier = read_header_string(reader, "simd_tier")?;
        Ok(Self {
            version,
            flags,
            start_unix_ns,
            tile_cache_l1_bytes,
            tile_cache_l2_config,
            schema_hash,
            build_version,
            simd_tier,
        })
    }
}

/// One typed event stored in a `.wprst` wire-stream trace.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum WireTraceRecord {
    TileFrame {
        timestamp_ns: u64,
        wire_bytes: u64,
        header: RawBufferHeader,
        tiles: Vec<CompressedTile>,
    },
    VideoFrame {
        timestamp_ns: u64,
        wire_bytes: u64,
        frame: VideoFrame,
    },
    SurfaceSeed {
        timestamp_ns: u64,
        client: ClientId,
        surface: WlSurfaceId,
        metadata: BufferMetadata,
        zstd_bgra: Vec<u8>,
    },
    ResetTileCache {
        timestamp_ns: u64,
    },
    SurfaceDestroyed {
        timestamp_ns: u64,
        client: ClientId,
        surface: WlSurfaceId,
    },
}

impl WireTraceRecord {
    /// Returns the monotonic nanosecond timestamp offset from trace start.
    #[inline]
    pub const fn timestamp_ns(&self) -> u64 {
        match self {
            Self::TileFrame { timestamp_ns, .. }
            | Self::VideoFrame { timestamp_ns, .. }
            | Self::SurfaceSeed { timestamp_ns, .. }
            | Self::ResetTileCache { timestamp_ns }
            | Self::SurfaceDestroyed { timestamp_ns, .. } => *timestamp_ns,
        }
    }

    /// Returns the binary [`RecordKind`] discriminator for this record.
    #[inline]
    pub const fn kind(&self) -> RecordKind {
        match self {
            Self::TileFrame { .. } => RecordKind::TileFrame,
            Self::VideoFrame { .. } => RecordKind::VideoFrame,
            Self::SurfaceSeed { .. } => RecordKind::SurfaceSeed,
            Self::ResetTileCache { .. } => RecordKind::ResetTileCache,
            Self::SurfaceDestroyed { .. } => RecordKind::SurfaceDestroyed,
        }
    }
}

/// Computes the exact serialized wire byte count of a tile frame (`RawBufferHeader`
/// plus all streamed [`CompressedTile`] payloads).
#[inline]
pub fn tile_frame_wire_bytes(header: &RawBufferHeader, tiles: &[CompressedTile]) -> u64 {
    filtering::header_wire_bytes(header) + tiles.iter().map(filtering::tile_wire_bytes).sum::<u64>()
}

/// Computes a deterministic 64-bit FNV-1a hash over tightly packed pixel bytes.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn combine_hash(acc: u64, value: u64) -> u64 {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = acc;
    for b in value.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Copies the visible `width * height * 4` BGRA bytes out of a possibly
/// stride-padded source slice into a tightly packed `Vec<u8>`.
pub fn pack_bgra_rows(
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
) -> Result<Vec<u8>> {
    let row_bytes = width
        .checked_mul(4)
        .context(loc!(), "Width * 4 overflow while packing BGRA rows.")?;
    if src_stride < row_bytes {
        bail!("Source stride {src_stride} < row_bytes {row_bytes}.");
    }
    let total_packed = row_bytes
        .checked_mul(height)
        .context(loc!(), "Frame byte size overflow while packing BGRA rows.")?;
    if height == 0 || width == 0 {
        return Ok(Vec::new());
    }
    let required_src = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
        .context(loc!(), "Source slice required length overflow.")?;
    if src.len() < required_src {
        bail!(
            "Source slice length {} < required {required_src} for {width}x{height} (stride {src_stride}).",
            src.len()
        );
    }

    if src_stride == row_bytes {
        return Ok(src[..total_packed].to_vec());
    }
    let mut out = vec![0u8; total_packed];
    for y in 0..height {
        let src_off = y * src_stride;
        let dst_off = y * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
    }
    Ok(out)
}

/// Zstd-compresses tightly packed BGRA pixel bytes for a [`WireTraceRecord::SurfaceSeed`].
pub fn encode_surface_seed_bgra(packed_bgra: &[u8]) -> Result<Vec<u8>> {
    zstd::bulk::compress(packed_bgra, 1).context(loc!(), "Failed to Zstd-compress SurfaceSeed.")
}

/// Decompresses a [`WireTraceRecord::SurfaceSeed`] Zstd payload with strict
/// upper-bound enforcement (`expected_bytes`), rejecting truncated or oversized
/// payloads.
pub fn decode_surface_seed_bgra(zstd_bgra: &[u8], expected_bytes: usize) -> Result<Vec<u8>> {
    let decoder = zstd::stream::read::Decoder::new(Cursor::new(zstd_bgra))
        .context(loc!(), "Failed to initialize Zstd decoder for SurfaceSeed.")?;
    let limit = (expected_bytes as u64).saturating_add(1);
    let mut out = Vec::with_capacity(expected_bytes.min(1024 * 1024));
    decoder
        .take(limit)
        .read_to_end(&mut out)
        .context(loc!(), "Failed to decompress SurfaceSeed Zstd payload.")?;
    if out.len() != expected_bytes {
        bail!(
            "SurfaceSeed decompressed to {} bytes (expected exact {expected_bytes}).",
            out.len()
        );
    }
    Ok(out)
}

/// Validates a user-supplied output path for `--record-wire` /
/// `StartWireRecord`.
pub fn validate_record_wire_path(path: &Path) -> Result<String> {
    let raw = path
        .to_str()
        .context(loc!(), "Wire trace path must be valid UTF-8.")?;
    if raw.trim().is_empty() || raw.contains('\0') {
        bail!("Wire trace path must be non-empty and must not contain NUL bytes.");
    }
    Ok(raw.to_string())
}

fn validate_seed_metadata(metadata: BufferMetadata) -> Result<usize> {
    let total_pixels = metadata.validate().location(loc!())?;
    let expected_stride = (metadata.width as usize)
        .checked_mul(4)
        .context(loc!(), "SurfaceSeed stride overflow.")?;
    if metadata.stride as usize != expected_stride {
        bail!(
            "SurfaceSeed metadata must be tightly packed (stride {} != width * 4 = {expected_stride}).",
            metadata.stride
        );
    }
    total_pixels
        .checked_mul(4)
        .context(loc!(), "SurfaceSeed byte size overflow.")
}

fn encode_record_payload(record: &WireTraceRecord, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    match record {
        WireTraceRecord::TileFrame { header, tiles, .. } => {
            filtering::validate_raw_buffer_header(header).location(loc!())?;
            if tiles.len() != header.tile_rects.len() {
                bail!(
                    "TileFrame tile count {} != header.tile_rects len {}.",
                    tiles.len(),
                    header.tile_rects.len()
                );
            }
            header.framed_write(out).location(loc!())?;
            let n_tiles = u32::try_from(tiles.len())
                .context(loc!(), "TileFrame tile count exceeds u32::MAX.")?;
            out.extend_from_slice(&n_tiles.to_le_bytes());
            let has_alpha = header.metadata.format == BufferFormat::Argb8888;
            for tile in tiles {
                let rect =
                    *header
                        .tile_rects
                        .get(tile.tile_idx as usize)
                        .with_context(loc!(), || {
                            format!(
                                "TileFrame tile_idx {} out of bounds for {} tile rects.",
                                tile.tile_idx,
                                header.tile_rects.len()
                            )
                        })?;
                tile.write_framed(rect, has_alpha, out).location(loc!())?;
            }
        },
        WireTraceRecord::VideoFrame { frame, .. } => {
            frame.validate().location(loc!())?;
            frame.framed_write(out).location(loc!())?;
        },
        WireTraceRecord::SurfaceSeed {
            client,
            surface,
            metadata,
            zstd_bgra,
            ..
        } => {
            validate_seed_metadata(*metadata)?;
            let zstd_len = u32::try_from(zstd_bgra.len())
                .context(loc!(), "SurfaceSeed zstd payload exceeds u32::MAX.")?;
            out.extend_from_slice(&client.0.to_le_bytes());
            out.extend_from_slice(&surface.0.to_le_bytes());
            out.extend_from_slice(&metadata.width.to_le_bytes());
            out.extend_from_slice(&metadata.height.to_le_bytes());
            out.extend_from_slice(&metadata.stride.to_le_bytes());
            out.push(u8::from(metadata.format));
            out.extend_from_slice(&zstd_len.to_le_bytes());
            out.extend_from_slice(zstd_bgra);
        },
        WireTraceRecord::ResetTileCache { .. } => {},
        WireTraceRecord::SurfaceDestroyed {
            client, surface, ..
        } => {
            out.extend_from_slice(&client.0.to_le_bytes());
            out.extend_from_slice(&surface.0.to_le_bytes());
        },
    }
    if out.len() > MAX_RECORD_PAYLOAD_BYTES {
        bail!(
            "Serialized wire trace record payload length {} exceeds limit {MAX_RECORD_PAYLOAD_BYTES}.",
            out.len()
        );
    }
    Ok(())
}

fn read_le_u32(cursor: &mut Cursor<&[u8]>, label: &str) -> Result<u32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf).with_context(loc!(), || {
        format!("Truncated wire trace payload reading {label}.")
    })?;
    Ok(u32::from_le_bytes(buf))
}

fn read_le_i32(cursor: &mut Cursor<&[u8]>, label: &str) -> Result<i32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf).with_context(loc!(), || {
        format!("Truncated wire trace payload reading {label}.")
    })?;
    Ok(i32::from_le_bytes(buf))
}

fn read_le_u64(cursor: &mut Cursor<&[u8]>, label: &str) -> Result<u64> {
    let mut buf = [0u8; 8];
    cursor.read_exact(&mut buf).with_context(loc!(), || {
        format!("Truncated wire trace payload reading {label}.")
    })?;
    Ok(u64::from_le_bytes(buf))
}

fn decode_record_payload(
    kind: RecordKind,
    timestamp_ns: u64,
    payload: &[u8],
) -> Result<WireTraceRecord> {
    let mut cursor = Cursor::new(payload);
    let record = match kind {
        RecordKind::TileFrame => {
            let header = RawBufferHeader::framed_read(&mut cursor).location(loc!())?;
            filtering::validate_raw_buffer_header(&header).location(loc!())?;
            let n_tiles = read_le_u32(&mut cursor, "tile count")? as usize;
            if n_tiles != header.tile_rects.len() {
                bail!(
                    "TileFrame payload tile count {n_tiles} != header.tile_rects len {}.",
                    header.tile_rects.len()
                );
            }
            let has_alpha = header.metadata.format == BufferFormat::Argb8888;
            let mut tiles = Vec::with_capacity(n_tiles);
            for _ in 0..n_tiles {
                let tile = CompressedTile::read_framed(&header.tile_rects, has_alpha, &mut cursor)
                    .location(loc!())?;
                tiles.push(tile);
            }
            let wire_bytes = tile_frame_wire_bytes(&header, &tiles);
            WireTraceRecord::TileFrame {
                timestamp_ns,
                wire_bytes,
                header,
                tiles,
            }
        },
        RecordKind::VideoFrame => {
            let frame = VideoFrame::framed_read(&mut cursor).location(loc!())?;
            let wire_bytes = frame.wire_bytes();
            WireTraceRecord::VideoFrame {
                timestamp_ns,
                wire_bytes,
                frame,
            }
        },
        RecordKind::SurfaceSeed => {
            let client = ClientId(read_le_u64(&mut cursor, "SurfaceSeed.client")?);
            let surface = WlSurfaceId(read_le_u64(&mut cursor, "SurfaceSeed.surface")?);
            let width = read_le_i32(&mut cursor, "SurfaceSeed.width")?;
            let height = read_le_i32(&mut cursor, "SurfaceSeed.height")?;
            let stride = read_le_i32(&mut cursor, "SurfaceSeed.stride")?;
            let mut fmt_byte = [0u8; 1];
            cursor
                .read_exact(&mut fmt_byte)
                .context(loc!(), "Truncated SurfaceSeed format byte.")?;
            let format = BufferFormat::try_from(fmt_byte[0]).map_err(|_| {
                anyhow!(
                    "Invalid BufferFormat discriminant {} in SurfaceSeed.",
                    fmt_byte[0]
                )
            })?;
            let metadata = BufferMetadata {
                width,
                height,
                stride,
                format,
            };
            validate_seed_metadata(metadata)?;
            let zstd_len = read_le_u32(&mut cursor, "SurfaceSeed.zstd_len")? as usize;
            let remaining = payload.len().saturating_sub(cursor.position() as usize);
            if zstd_len != remaining {
                bail!(
                    "SurfaceSeed zstd_len {zstd_len} does not match remaining payload bytes {remaining}."
                );
            }
            let mut zstd_bgra = vec![0u8; zstd_len];
            cursor
                .read_exact(&mut zstd_bgra)
                .context(loc!(), "Truncated SurfaceSeed zstd bytes.")?;
            WireTraceRecord::SurfaceSeed {
                timestamp_ns,
                client,
                surface,
                metadata,
                zstd_bgra,
            }
        },
        RecordKind::ResetTileCache => {
            if !payload.is_empty() {
                bail!(
                    "ResetTileCache record must have payload length 0 (got {}).",
                    payload.len()
                );
            }
            WireTraceRecord::ResetTileCache { timestamp_ns }
        },
        RecordKind::SurfaceDestroyed => {
            if payload.len() != 16 {
                bail!(
                    "SurfaceDestroyed record must have payload length 16 (got {}).",
                    payload.len()
                );
            }
            let client = ClientId(read_le_u64(&mut cursor, "SurfaceDestroyed.client")?);
            let surface = WlSurfaceId(read_le_u64(&mut cursor, "SurfaceDestroyed.surface")?);
            WireTraceRecord::SurfaceDestroyed {
                timestamp_ns,
                client,
                surface,
            }
        },
    };
    if cursor.position() as usize != payload.len() {
        bail!(
            "Trailing unparsed bytes in {kind:?} record payload ({} of {} bytes consumed).",
            cursor.position(),
            payload.len()
        );
    }
    Ok(record)
}

/// Streaming serializer for `.wprst` wire-stream traces.
pub struct WireTraceWriter<W: Write> {
    writer: W,
    scratch: Vec<u8>,
    bytes_written: u64,
}

impl<W: Write> WireTraceWriter<W> {
    /// Writes `header` immediately and returns a ready [`WireTraceWriter`].
    pub fn new(mut writer: W, header: &WireTraceHeader) -> Result<Self> {
        let bytes_written = header.write_to(&mut writer).location(loc!())?;
        Ok(Self {
            writer,
            scratch: Vec::new(),
            bytes_written,
        })
    }

    /// Encodes and writes one [`WireTraceRecord`], returning the total framed
    /// bytes written (13-byte record header + payload).
    pub fn write_record(&mut self, record: &WireTraceRecord) -> Result<u64> {
        encode_record_payload(record, &mut self.scratch).location(loc!())?;
        let payload_len = u32::try_from(self.scratch.len())
            .expect("encode_record_payload enforces <= MAX_RECORD_PAYLOAD_BYTES");
        let mut rec_hdr = [0u8; 13];
        rec_hdr[0] = u8::from(record.kind());
        rec_hdr[1..9].copy_from_slice(&record.timestamp_ns().to_le_bytes());
        rec_hdr[9..13].copy_from_slice(&payload_len.to_le_bytes());

        self.writer.write_all(&rec_hdr).location(loc!())?;
        self.writer.write_all(&self.scratch).location(loc!())?;
        let written = 13 + self.scratch.len() as u64;
        self.bytes_written += written;
        Ok(written)
    }

    /// Flushes the underlying writer.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().location(loc!())
    }

    /// Total bytes written so far (header + all written records).
    #[inline]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Consumes the writer and returns the inner `W`.
    pub fn into_inner(self) -> W {
        self.writer
    }
}

fn read_first_byte_or_eof<R: Read>(reader: &mut R) -> Result<Option<u8>> {
    let mut byte = [0u8; 1];
    loop {
        match reader.read(&mut byte) {
            Ok(0) => return Ok(None),
            Ok(1) => return Ok(Some(byte[0])),
            Ok(_) => unreachable!("1-byte read cannot return > 1"),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err).location(loc!()),
        }
    }
}

/// Streaming parser for `.wprst` wire-stream traces.
pub struct WireTraceReader<R: Read> {
    reader: R,
    header: WireTraceHeader,
}

impl<R: Read> WireTraceReader<R> {
    /// Parses and validates the `.wprst` header from `reader`.
    pub fn new(mut reader: R) -> Result<Self> {
        let header = WireTraceHeader::read_from(&mut reader).location(loc!())?;
        Ok(Self { reader, header })
    }

    /// Returns the parsed [`WireTraceHeader`].
    #[inline]
    pub const fn header(&self) -> &WireTraceHeader {
        &self.header
    }

    /// Reads the next [`WireTraceRecord`].
    ///
    /// Returns `Ok(None)` on an exact EOF at a record boundary, and `Err` on
    /// truncated headers/payloads, unknown record kinds, oversized payloads, or
    /// malformed inner framing.
    pub fn next_record(&mut self) -> Result<Option<WireTraceRecord>> {
        let Some(kind_byte) = read_first_byte_or_eof(&mut self.reader)? else {
            return Ok(None);
        };
        let mut rest = [0u8; 12];
        self.reader
            .read_exact(&mut rest)
            .context(loc!(), "Truncated wire trace record header.")?;
        let kind = RecordKind::try_from(kind_byte)
            .map_err(|_| anyhow!("Unknown wire trace record kind {kind_byte}."))?;
        let timestamp_ns = u64::from_le_bytes(rest[0..8].try_into().unwrap());
        let payload_len = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
        if payload_len > MAX_RECORD_PAYLOAD_BYTES {
            bail!(
                "Wire trace record payload length {payload_len} exceeds limit {MAX_RECORD_PAYLOAD_BYTES}."
            );
        }

        // Read via `take` so a corrupt header claiming a huge length on a
        // truncated file never pre-allocates 128 MiB before hitting EOF.
        let mut payload = Vec::with_capacity(payload_len.min(64 * 1024));
        let n_read = self
            .reader
            .by_ref()
            .take(payload_len as u64)
            .read_to_end(&mut payload)
            .context(loc!(), "Failed to read wire trace record payload.")?;
        if n_read != payload_len {
            bail!(
                "Truncated wire trace {kind:?} record payload ({n_read} of {payload_len} bytes)."
            );
        }

        let record = decode_record_payload(kind, timestamp_ns, &payload).location(loc!())?;
        Ok(Some(record))
    }
}

enum RecorderMsg {
    Record(WireTraceRecord),
    UncompressedSeed {
        timestamp_ns: u64,
        client: ClientId,
        surface: WlSurfaceId,
        metadata: BufferMetadata,
        packed_bgra: Vec<u8>,
    },
}

struct WireRecordShared {
    path: String,
    active: AtomicBool,
    awaiting_sync: AtomicBool,
    failed: AtomicBool,
    frames_recorded: AtomicU64,
    video_frames_recorded: AtomicU64,
    bytes_written: AtomicU64,
    dropped_frames: AtomicU64,
    last_error: Mutex<Option<String>>,
}

impl WireRecordShared {
    fn snapshot(&self) -> WireRecordStatus {
        WireRecordStatus {
            active: self.active.load(Ordering::Acquire),
            path: Some(self.path.clone()),
            frames_recorded: self.frames_recorded.load(Ordering::Relaxed),
            video_frames_recorded: self.video_frames_recorded.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            dropped_frames: self.dropped_frames.load(Ordering::Relaxed),
            awaiting_sync: self.awaiting_sync.load(Ordering::Acquire),
            last_error: self
                .last_error
                .lock()
                .expect("wire recorder error mutex poisoned")
                .clone(),
        }
    }

    fn record_error(&self, err: &anyhow::Error) {
        let mut guard = self
            .last_error
            .lock()
            .expect("wire recorder error mutex poisoned");
        if guard.is_none() {
            *guard = Some(err.to_string());
        }
        self.failed.store(true, Ordering::Release);
        self.active.store(false, Ordering::Release);
        self.awaiting_sync.store(false, Ordering::Release);
    }
}

/// Thread-safe, read-only handle for querying live [`WireRecordStatus`]
/// snapshots without locking the decode or disk-writer threads.
#[derive(Clone)]
pub struct WireRecordStatusHandle {
    shared: Arc<WireRecordShared>,
}

impl WireRecordStatusHandle {
    /// Returns whether the recorder is currently active.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.shared.active.load(Ordering::Acquire)
    }

    /// Captures a point-in-time [`WireRecordStatus`] snapshot.
    pub fn status(&self) -> WireRecordStatus {
        self.shared.snapshot()
    }
}

fn wire_recorder_writer_loop(
    mut trace_writer: WireTraceWriter<BufWriter<File>>,
    rx: Receiver<RecorderMsg>,
    shared: Arc<WireRecordShared>,
) {
    while let Ok(msg) = rx.recv() {
        if shared.failed.load(Ordering::Acquire) {
            continue;
        }
        let record = match msg {
            RecorderMsg::Record(rec) => rec,
            RecorderMsg::UncompressedSeed {
                timestamp_ns,
                client,
                surface,
                metadata,
                packed_bgra,
            } => match encode_surface_seed_bgra(&packed_bgra) {
                Ok(zstd_bgra) => WireTraceRecord::SurfaceSeed {
                    timestamp_ns,
                    client,
                    surface,
                    metadata,
                    zstd_bgra,
                },
                Err(err) => {
                    warn!(?err, "Wire trace recorder failed to compress SurfaceSeed.");
                    shared.record_error(&err);
                    continue;
                },
            },
        };

        let kind = record.kind();
        match trace_writer.write_record(&record) {
            Ok(written) => {
                shared.bytes_written.fetch_add(written, Ordering::Relaxed);
                match kind {
                    RecordKind::TileFrame => {
                        shared.frames_recorded.fetch_add(1, Ordering::Relaxed);
                    },
                    RecordKind::VideoFrame => {
                        shared.video_frames_recorded.fetch_add(1, Ordering::Relaxed);
                    },
                    RecordKind::SurfaceSeed
                    | RecordKind::ResetTileCache
                    | RecordKind::SurfaceDestroyed => {},
                }
            },
            Err(err) => {
                warn!(
                    path = %shared.path,
                    ?err,
                    "Wire trace recorder write failed; stopping further writes.",
                );
                shared.record_error(&err);
            },
        }
    }

    if !shared.failed.load(Ordering::Acquire)
        && let Err(err) = trace_writer.flush()
    {
        warn!(
            path = %shared.path,
            ?err,
            "Wire trace recorder flush failed on shutdown.",
        );
        shared.record_error(&err);
    }
}

/// Asynchronous buffered `.wprst` wire-stream recorder backed by a dedicated
/// `"wprsc-wire-rec"` writer thread and a bounded channel so disk I/O never
/// blocks `wprsc-decode` or the Wayland event loop.
pub struct WireTraceRecorder {
    started_at: Instant,
    tx: Option<Sender<RecorderMsg>>,
    writer_thread: Option<JoinHandle<()>>,
    shared: Arc<WireRecordShared>,
}

impl WireTraceRecorder {
    /// Creates or truncates `path` with mode `0o600` (on Unix), writes
    /// `header` synchronously so open/permission/ENOSPC errors fail fast, and
    /// spawns `"wprsc-wire-rec"`.
    #[instrument(skip(header), level = "debug")]
    pub fn start(path: &Path, header: &WireTraceHeader) -> Result<Self> {
        let path_str = validate_record_wire_path(path)?;

        let mut opts = OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let file = opts.open(path).with_context(loc!(), || {
            format!("Failed to open wire trace output file {path_str:?}.")
        })?;
        #[cfg(unix)]
        {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .with_context(loc!(), || {
                    format!("Failed to set 0600 permissions on wire trace {path_str:?}.")
                })?;
        }

        let buf_writer = BufWriter::with_capacity(RECORDER_BUF_CAPACITY, file);
        let trace_writer = WireTraceWriter::new(buf_writer, header).location(loc!())?;
        let header_bytes = trace_writer.bytes_written();

        let shared = Arc::new(WireRecordShared {
            path: path_str,
            active: AtomicBool::new(true),
            awaiting_sync: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            frames_recorded: AtomicU64::new(0),
            video_frames_recorded: AtomicU64::new(0),
            bytes_written: AtomicU64::new(header_bytes),
            dropped_frames: AtomicU64::new(0),
            last_error: Mutex::new(None),
        });

        let (tx, rx) = crossbeam_channel::bounded(RECORDER_CHANNEL_CAPACITY);
        let thread_shared = Arc::clone(&shared);
        let writer_thread = thread::Builder::new()
            .name("wprsc-wire-rec".to_string())
            .spawn(move || wire_recorder_writer_loop(trace_writer, rx, thread_shared))
            .context(loc!(), "Failed to spawn wprsc-wire-rec writer thread.")?;

        Ok(Self {
            started_at: Instant::now(),
            tx: Some(tx),
            writer_thread: Some(writer_thread),
            shared,
        })
    }

    /// Returns a cloneable read-only handle for live status queries.
    pub fn status_handle(&self) -> WireRecordStatusHandle {
        WireRecordStatusHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Monotonic nanoseconds elapsed since this recording session started.
    #[inline]
    pub fn elapsed_ns(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Updates the `awaiting_sync` flag shown in [`WireRecordStatus`].
    #[inline]
    pub fn set_awaiting_sync(&self, awaiting: bool) {
        self.shared.awaiting_sync.store(awaiting, Ordering::Release);
    }

    /// Returns whether the recorder is waiting for a clean post-reset frame.
    #[inline]
    pub fn awaiting_sync(&self) -> bool {
        self.shared.awaiting_sync.load(Ordering::Acquire)
    }

    /// Returns whether the writer thread encountered a fatal I/O error.
    #[inline]
    pub fn has_failed(&self) -> bool {
        self.shared.failed.load(Ordering::Acquire)
    }

    /// Enqueues a [`WireTraceRecord`] without blocking. Increments
    /// `dropped_frames` if the writer queue is full.
    pub fn try_record(&self, record: WireTraceRecord) -> bool {
        self.try_send_msg(RecorderMsg::Record(record))
    }

    /// Enqueues a tightly packed BGRA surface snapshot for off-thread Zstd
    /// compression and recording as [`WireTraceRecord::SurfaceSeed`].
    pub fn try_record_uncompressed_seed(
        &self,
        timestamp_ns: u64,
        client: ClientId,
        surface: WlSurfaceId,
        metadata: BufferMetadata,
        packed_bgra: Vec<u8>,
    ) -> bool {
        self.try_send_msg(RecorderMsg::UncompressedSeed {
            timestamp_ns,
            client,
            surface,
            metadata,
            packed_bgra,
        })
    }

    fn try_send_msg(&self, msg: RecorderMsg) -> bool {
        if self.shared.failed.load(Ordering::Acquire) {
            return false;
        }
        let Some(tx) = self.tx.as_ref() else {
            return false;
        };
        match tx.try_send(msg) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => {
                self.shared.dropped_frames.fetch_add(1, Ordering::Relaxed);
                false
            },
            Err(TrySendError::Disconnected(_)) => {
                self.shared.failed.store(true, Ordering::Release);
                self.shared.active.store(false, Ordering::Release);
                false
            },
        }
    }

    /// Returns a live [`WireRecordStatus`] snapshot.
    pub fn status(&self) -> WireRecordStatus {
        self.shared.snapshot()
    }

    fn shutdown_inner(&mut self) {
        self.shared.active.store(false, Ordering::Release);
        self.shared.awaiting_sync.store(false, Ordering::Release);
        drop(self.tx.take());
        if let Some(handle) = self.writer_thread.take() {
            // Joining only fails if the writer thread panicked; propagate loudly
            // in tests and log in teardown.
            if let Err(err) = handle.join() {
                warn!(?err, "wprsc-wire-rec writer thread panicked on join.");
            }
        }
    }

    /// Stops recording, flushes all queued records to disk, joins the writer
    /// thread, and returns the final [`WireRecordStatus`].
    pub fn stop(mut self) -> WireRecordStatus {
        self.shutdown_inner();
        self.shared.snapshot()
    }
}

impl Drop for WireTraceRecorder {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

/// Per-codec tile / frame counts or wire bytes accumulated during trace
/// inspection or replay.
#[derive(
    Debug, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct TileKindMetrics {
    pub solid: u64,
    pub palette: u64,
    pub aos_zstd: u64,
    pub jpeg: u64,
    pub cache_hit: u64,
    pub copy_rect: u64,
    pub av1: u64,
}

#[inline]
const fn encoded_bytes_wire_len(encoded: &EncodedBytes) -> u64 {
    match encoded {
        EncodedBytes::Uncompressed(data) | EncodedBytes::Zstd(data) => 1 + 4 + data.len() as u64,
    }
}

#[inline]
const fn alpha_channel_wire_len(alpha: &AlphaChannel) -> u64 {
    match alpha {
        AlphaChannel::Omitted => 0,
        AlphaChannel::Constant(_) => 2,
        AlphaChannel::Uncompressed(data) | AlphaChannel::Zstd(data) => 1 + 4 + data.len() as u64,
    }
}

#[inline]
const fn leaf_payload_wire_body_bytes(leaf: &LeafPayload) -> u64 {
    match leaf {
        LeafPayload::Solid(px) => {
            if px[3] == 0xFF {
                3
            } else {
                4
            }
        },
        LeafPayload::Palette { palette, data, .. } => {
            1 + palette.len() as u64 + encoded_bytes_wire_len(data)
        },
        LeafPayload::AosZstd {
            predictors,
            color,
            alpha,
        } => {
            predictors.len() as u64 + encoded_bytes_wire_len(color) + alpha_channel_wire_len(alpha)
        },
        LeafPayload::Jpeg {
            quality: _,
            data,
            alpha,
        } => 1 + 4 + data.len() as u64 + alpha_channel_wire_len(alpha),
    }
}

fn accumulate_leaf_metrics(
    leaf: &LeafPayload,
    bytes: u64,
    counts: &mut TileKindMetrics,
    wire_bytes: &mut TileKindMetrics,
) {
    match leaf {
        LeafPayload::Solid(_) => {
            counts.solid += 1;
            wire_bytes.solid += bytes;
        },
        LeafPayload::Palette { .. } => {
            counts.palette += 1;
            wire_bytes.palette += bytes;
        },
        LeafPayload::AosZstd { .. } => {
            counts.aos_zstd += 1;
            wire_bytes.aos_zstd += bytes;
        },
        LeafPayload::Jpeg { .. } => {
            counts.jpeg += 1;
            wire_bytes.jpeg += bytes;
        },
    }
}

fn accumulate_tile_frame_metrics(
    header: &RawBufferHeader,
    tiles: &[CompressedTile],
    counts: &mut TileKindMetrics,
    wire_bytes: &mut TileKindMetrics,
) {
    const COPY_RECT_WIRE_BYTES: u64 = 24;
    const SUB_TILE_PREFIX_BYTES: u64 = 16 + 1;

    let copy_cnt = header.copy_rects.len() as u64;
    counts.copy_rect += copy_cnt;
    wire_bytes.copy_rect += copy_cnt * COPY_RECT_WIRE_BYTES;

    for tile in tiles {
        match &tile.payload {
            TilePayload::CacheHit(_) => {
                counts.cache_hit += 1;
                wire_bytes.cache_hit += filtering::tile_wire_bytes(tile);
            },
            TilePayload::Leaf(leaf) => {
                accumulate_leaf_metrics(leaf, filtering::tile_wire_bytes(tile), counts, wire_bytes);
            },
            TilePayload::Split(subs) => {
                for sub in subs {
                    let sub_bytes =
                        SUB_TILE_PREFIX_BYTES + leaf_payload_wire_body_bytes(&sub.payload);
                    accumulate_leaf_metrics(&sub.payload, sub_bytes, counts, wire_bytes);
                }
            },
        }
    }
}

/// Classification of one frame emitted by [`WireTraceReplayer`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayedFrameKind {
    TileFull,
    TileIncremental,
    Video,
}

/// Borrowed view of one reconstructed packed BGRA frame yielded during offline
/// trace replay.
#[derive(Debug)]
pub struct ReplayedFrame<'a> {
    pub index: u64,
    pub timestamp_ns: u64,
    pub client: ClientId,
    pub surface: WlSurfaceId,
    pub metadata: BufferMetadata,
    pub wire_bytes: u64,
    pub kind: ReplayedFrameKind,
    pub pixels: &'a [u8],
    pub frame_hash: u64,
}

/// Aggregate statistics returned by [`WireTraceReplayer::replay_frames`].
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct ReplayStats {
    pub tile_frames: u64,
    pub video_frames: u64,
    pub surface_seeds: u64,
    pub cache_resets: u64,
    pub surfaces_destroyed: u64,
    pub total_wire_bytes: u64,
    pub total_decode_ms: f64,
    pub per_tile_counts: TileKindMetrics,
    pub per_tile_wire_bytes: TileKindMetrics,
    pub final_hash: u64,
    pub tile_cache_summary: ClientTileCacheSummary,
}

impl Default for ReplayStats {
    fn default() -> Self {
        Self {
            tile_frames: 0,
            video_frames: 0,
            surface_seeds: 0,
            cache_resets: 0,
            surfaces_destroyed: 0,
            total_wire_bytes: 0,
            total_decode_ms: 0.0,
            per_tile_counts: TileKindMetrics::default(),
            per_tile_wire_bytes: TileKindMetrics::default(),
            final_hash: 0xcbf2_9ce4_8422_2325,
            tile_cache_summary: ClientTileCacheSummary::default(),
        }
    }
}

/// Runtime options for [`WireTraceReplayer`].
#[derive(Debug, Clone, Default)]
pub struct ReplayConfig {
    pub threads: Option<usize>,
    pub tile_cache_l1_bytes: Option<usize>,
}

struct ReplayedCanvas {
    metadata: BufferMetadata,
    pixels: Vec<Vec4u8>,
}

fn snapshot_client_tile_cache(cache: &ClientTileCache) -> ClientTileCacheSummary {
    let active_l2 = cache.active_l2();
    ClientTileCacheSummary {
        enabled: active_l2.is_enabled(),
        l1_entries: cache.l1_occupied_slots(),
        l1_bytes: cache.l1_used_bytes(),
        l1_budget_bytes: cache.configured_l1_bytes(),
        l2_entries: cache.occupied_slots(),
        l2_max_entries: active_l2.max_slots as usize,
        l2_bytes: cache.used_bytes(),
        l2_budget_bytes: active_l2.l2_budget_bytes as usize,
        small_entries: cache.small_slots(),
        main_entries: cache.main_slots(),
        resumed: false,
        last_applied_seq: 0,
    }
}

fn resolve_worker_threads(threads: Option<usize>) -> Result<std::num::NonZeroUsize> {
    match threads {
        Some(0) => bail!("Thread count must be >= 1."),
        Some(n) => Ok(std::num::NonZeroUsize::new(n).expect("checked > 0")),
        None => Ok(default_worker_count()),
    }
}

fn update_final_hash(
    final_hash: &mut u64,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    frame_hash: u64,
) {
    let mut h = *final_hash;
    h = combine_hash(h, client.0);
    h = combine_hash(h, surface.0);
    h = combine_hash(h, metadata.width as u64);
    h = combine_hash(h, metadata.height as u64);
    h = combine_hash(h, frame_hash);
    *final_hash = h;
}

/// Offline lockstep decoder and frame-reconstruction engine for `.wprst`
/// wire-stream traces. Requires zero Wayland or compositor runtime.
pub struct WireTraceReplayer {
    header: WireTraceHeader,
    decompressor: ShardingDecompressor,
    tile_cache: ClientTileCache,
    canvases: HashMap<ClientSurface, ReplayedCanvas>,
    #[cfg(feature = "av1")]
    video_decoders: HashMap<ClientSurface, (u32, u32, Av1Decoder)>,
    frame_index: u64,
    decode_elapsed: Duration,
    stats: ReplayStats,
}

impl WireTraceReplayer {
    /// Initializes a replayer configured from `header` and optional `config`
    /// overrides (worker thread count and L1 decoded tile-cache budget).
    pub fn new(header: WireTraceHeader, config: ReplayConfig) -> Result<Self> {
        let threads = resolve_worker_threads(config.threads)?;
        let l1_bytes = config
            .tile_cache_l1_bytes
            .unwrap_or_else(|| usize::try_from(header.tile_cache_l1_bytes).unwrap_or(usize::MAX));
        let tile_cache = ClientTileCache::with_budgets(l1_bytes, header.tile_cache_l2_config);
        let decompressor = ShardingDecompressor::new(threads).location(loc!())?;
        Ok(Self {
            header,
            decompressor,
            tile_cache,
            canvases: HashMap::new(),
            #[cfg(feature = "av1")]
            video_decoders: HashMap::new(),
            frame_index: 0,
            decode_elapsed: Duration::ZERO,
            stats: ReplayStats::default(),
        })
    }

    /// Returns the trace header this replayer was initialized with.
    #[inline]
    pub const fn header(&self) -> &WireTraceHeader {
        &self.header
    }

    /// Applies one [`WireTraceRecord`] to the replayer's canvases, tile cache,
    /// and video decoders, invoking `on_frame` whenever a frame is produced.
    pub fn replay_record<F>(&mut self, record: WireTraceRecord, on_frame: &mut F) -> Result<()>
    where
        F: FnMut(ReplayedFrame<'_>) -> Result<()>,
    {
        match record {
            WireTraceRecord::SurfaceSeed {
                client,
                surface,
                metadata,
                zstd_bgra,
                ..
            } => {
                let expected_bytes = validate_seed_metadata(metadata)?;
                let raw = decode_surface_seed_bgra(&zstd_bgra, expected_bytes)?;
                let mut pixels = vec![Vec4u8(0, 0, 0, 0); expected_bytes / 4];
                bytemuck::cast_slice_mut::<Vec4u8, u8>(&mut pixels).copy_from_slice(&raw);
                let key = ClientSurface { client, surface };
                self.canvases
                    .insert(key, ReplayedCanvas { metadata, pixels });
                self.stats.surface_seeds += 1;
            },
            WireTraceRecord::ResetTileCache { .. } => {
                self.tile_cache.clear();
                self.stats.cache_resets += 1;
            },
            WireTraceRecord::SurfaceDestroyed {
                client, surface, ..
            } => {
                let key = ClientSurface { client, surface };
                self.canvases.remove(&key);
                #[cfg(feature = "av1")]
                self.video_decoders.remove(&key);
                self.stats.surfaces_destroyed += 1;
            },
            WireTraceRecord::TileFrame {
                timestamp_ns,
                wire_bytes,
                header,
                tiles,
            } => {
                filtering::validate_raw_buffer_header(&header).location(loc!())?;
                let width = header.metadata.width as usize;
                let height = header.metadata.height as usize;
                let packed_stride = width * 4;
                let packed_meta = BufferMetadata {
                    width: header.metadata.width,
                    height: header.metadata.height,
                    stride: packed_stride as i32,
                    format: header.metadata.format,
                };
                let key = ClientSurface {
                    client: header.client,
                    surface: header.surface,
                };
                let is_incremental = header.incremental || !header.copy_rects.is_empty();
                let pixel_count = width * height;

                let canvas = if is_incremental {
                    let Some(existing) = self.canvases.get_mut(&key) else {
                        bail!(
                            "Incremental TileFrame for client={} surface={} arrived without a prior full frame or SurfaceSeed.",
                            header.client.0,
                            header.surface.0
                        );
                    };
                    if existing.metadata.width != packed_meta.width
                        || existing.metadata.height != packed_meta.height
                        || existing.metadata.format != packed_meta.format
                    {
                        bail!(
                            "Incremental TileFrame metadata mismatch for client={} surface={}: canvas {:?} vs frame {:?}.",
                            header.client.0,
                            header.surface.0,
                            existing.metadata,
                            packed_meta
                        );
                    }
                    existing
                } else {
                    let entry = self.canvases.entry(key).or_insert_with(|| ReplayedCanvas {
                        metadata: packed_meta,
                        pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                    });
                    if entry.pixels.len() != pixel_count {
                        entry.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
                    }
                    entry.metadata = packed_meta;
                    entry
                };

                let start = Instant::now();
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
                if is_incremental && !header.copy_rects.is_empty() {
                    filtering::apply_copy_rects_in_place_parallel(
                        dst_bytes,
                        packed_stride,
                        &header.copy_rects,
                        &mut self.decompressor,
                    );
                }
                filtering::decompress_and_unfilter_tiles_with_stride(
                    &header,
                    &tiles,
                    &mut self.decompressor,
                    dst_bytes,
                    packed_stride,
                    Some(&mut self.tile_cache),
                )
                .location(loc!())?;
                self.decode_elapsed += start.elapsed();

                self.stats.tile_frames += 1;
                self.stats.total_wire_bytes += wire_bytes;
                accumulate_tile_frame_metrics(
                    &header,
                    &tiles,
                    &mut self.stats.per_tile_counts,
                    &mut self.stats.per_tile_wire_bytes,
                );

                let pixels: &[u8] = bytemuck::cast_slice(&canvas.pixels);
                let frame_hash = fnv1a_64(pixels);
                update_final_hash(
                    &mut self.stats.final_hash,
                    header.client,
                    header.surface,
                    packed_meta,
                    frame_hash,
                );
                let index = self.frame_index;
                self.frame_index += 1;
                on_frame(ReplayedFrame {
                    index,
                    timestamp_ns,
                    client: header.client,
                    surface: header.surface,
                    metadata: packed_meta,
                    wire_bytes,
                    kind: if is_incremental {
                        ReplayedFrameKind::TileIncremental
                    } else {
                        ReplayedFrameKind::TileFull
                    },
                    pixels,
                    frame_hash,
                })?;
            },
            WireTraceRecord::VideoFrame {
                timestamp_ns,
                wire_bytes,
                frame,
            } => {
                #[cfg(not(feature = "av1"))]
                {
                    let _ = (timestamp_ns, wire_bytes, frame);
                    bail!(
                        "Wire trace contains AV1 VideoFrame records; rebuild with the `av1` Cargo feature enabled to replay them."
                    );
                }
                #[cfg(feature = "av1")]
                {
                    frame.validate().location(loc!())?;
                    let display_w = frame.metadata.width as u32;
                    let display_h = frame.metadata.height as u32;
                    let packed_stride = (display_w as usize) * 4;
                    let packed_meta = BufferMetadata {
                        width: frame.metadata.width,
                        height: frame.metadata.height,
                        stride: packed_stride as i32,
                        format: frame.metadata.format,
                    };
                    let pixel_count = (display_w as usize) * (display_h as usize);
                    let dst_rect = frame.dst_rect();
                    let is_full = frame.is_full_surface();
                    let key = ClientSurface {
                        client: frame.client,
                        surface: frame.surface,
                    };
                    let canvas = if is_full {
                        let entry = self.canvases.entry(key).or_insert_with(|| ReplayedCanvas {
                            metadata: packed_meta,
                            pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                        });
                        if entry.pixels.len() != pixel_count {
                            entry.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
                        }
                        entry.metadata = packed_meta;
                        entry
                    } else {
                        let Some(existing) = self.canvases.get_mut(&key) else {
                            bail!(
                                "Sub-rect VideoFrame for client={} surface={} arrived without a prior full frame or SurfaceSeed.",
                                frame.client.0,
                                frame.surface.0
                            );
                        };
                        if existing.metadata.width != packed_meta.width
                            || existing.metadata.height != packed_meta.height
                            || existing.metadata.format != packed_meta.format
                        {
                            bail!(
                                "Sub-rect VideoFrame metadata mismatch for client={} surface={}: canvas {:?} vs frame {:?}.",
                                frame.client.0,
                                frame.surface.0,
                                existing.metadata,
                                packed_meta
                            );
                        }
                        existing
                    };

                    let start = Instant::now();
                    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
                    let offset = (dst_rect.y as usize) * packed_stride + (dst_rect.x as usize) * 4;
                    match frame.codec {
                        VideoCodec::Av1 => {
                            let needs_new =
                                self.video_decoders.get(&key).is_none_or(|&(ew, eh, _)| {
                                    ew != frame.encoded_width || eh != frame.encoded_height
                                });
                            if needs_new {
                                let n_threads = self.decompressor.parallelism().min(4) as u32;
                                let decoder = Av1Decoder::new(n_threads).location(loc!())?;
                                self.video_decoders.insert(
                                    key,
                                    (frame.encoded_width, frame.encoded_height, decoder),
                                );
                            }
                            let (_, _, decoder) = self
                                .video_decoders
                                .get_mut(&key)
                                .expect("video decoder inserted above");
                            if let Err(err) = decoder.decode_to_bgra(
                                &frame.payload,
                                frame.encoded_width,
                                frame.encoded_height,
                                frame.color_space,
                                &mut dst_bytes[offset..],
                                packed_stride,
                                dst_rect.w,
                                dst_rect.h,
                            ) {
                                self.video_decoders.remove(&key);
                                return Err(err).location(loc!());
                            }
                        },
                    }
                    self.decode_elapsed += start.elapsed();

                    self.stats.video_frames += 1;
                    self.stats.total_wire_bytes += wire_bytes;
                    self.stats.per_tile_counts.av1 += 1;
                    self.stats.per_tile_wire_bytes.av1 += wire_bytes;

                    let pixels: &[u8] = bytemuck::cast_slice(&canvas.pixels);
                    let frame_hash = fnv1a_64(pixels);
                    update_final_hash(
                        &mut self.stats.final_hash,
                        frame.client,
                        frame.surface,
                        packed_meta,
                        frame_hash,
                    );
                    let index = self.frame_index;
                    self.frame_index += 1;
                    on_frame(ReplayedFrame {
                        index,
                        timestamp_ns,
                        client: frame.client,
                        surface: frame.surface,
                        metadata: packed_meta,
                        wire_bytes,
                        kind: ReplayedFrameKind::Video,
                        pixels,
                        frame_hash,
                    })?;
                }
            },
        }
        Ok(())
    }

    /// Finalizes and returns the accumulated [`ReplayStats`] snapshot.
    pub fn finish_stats(&mut self) -> ReplayStats {
        self.stats.total_decode_ms = self.decode_elapsed.as_secs_f64() * 1000.0;
        self.stats.tile_cache_summary = snapshot_client_tile_cache(&self.tile_cache);
        self.stats.clone()
    }

    /// Replays all remaining records from `reader`, invoking `on_frame` for
    /// each reconstructed frame and returning aggregate [`ReplayStats`].
    #[instrument(skip_all, level = "debug")]
    pub fn replay_frames<R: Read, F>(
        &mut self,
        reader: &mut WireTraceReader<R>,
        mut on_frame: F,
    ) -> Result<ReplayStats>
    where
        F: FnMut(ReplayedFrame<'_>) -> Result<()>,
    {
        while let Some(record) = reader.next_record().location(loc!())? {
            self.replay_record(record, &mut on_frame)?;
        }
        Ok(self.finish_stats())
    }
}

/// Per-surface summary emitted by [`inspect_trace`].
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct SurfaceInspectSummary {
    pub client_id: u64,
    pub surface_id: u64,
    pub tile_frames: u64,
    pub video_frames: u64,
    pub surface_seeds: u64,
    pub wire_bytes: u64,
    pub last_size: Option<[i32; 2]>,
}

/// Metadata and codec-distribution report returned by [`inspect_trace`] without
/// performing pixel decoding.
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct TraceInspectReport {
    pub header: WireTraceHeaderSummary,
    pub tile_frames: u64,
    pub video_frames: u64,
    pub surface_seeds: u64,
    pub cache_resets: u64,
    pub surfaces_destroyed: u64,
    pub total_records: u64,
    pub duration_ms: f64,
    pub total_wire_bytes: u64,
    pub per_tile_counts: TileKindMetrics,
    pub per_tile_wire_bytes: TileKindMetrics,
    pub surfaces: Vec<SurfaceInspectSummary>,
    pub truncated_tail: bool,
    pub tail_error: Option<String>,
}

/// Scans a `.wprst` stream and summarizes its header, records, surfaces, and
/// codec/wire-byte breakdown without decoding pixel payloads.
///
/// When `tolerant_eof` is `true`, a truncated trailing record stops scanning
/// gracefully and sets `truncated_tail = true` alongside `tail_error`.
#[instrument(skip_all, fields(tolerant_eof), level = "debug")]
pub fn inspect_trace<R: Read>(
    reader: &mut WireTraceReader<R>,
    tolerant_eof: bool,
) -> Result<TraceInspectReport> {
    let header_summary = WireTraceHeaderSummary::from(reader.header());
    let mut tile_frames = 0u64;
    let mut video_frames = 0u64;
    let mut surface_seeds = 0u64;
    let mut cache_resets = 0u64;
    let mut surfaces_destroyed = 0u64;
    let mut total_records = 0u64;
    let mut first_ts: Option<u64> = None;
    let mut last_ts: u64 = 0;
    let mut total_wire_bytes = 0u64;
    let mut per_tile_counts = TileKindMetrics::default();
    let mut per_tile_wire_bytes = TileKindMetrics::default();
    let mut surface_map: HashMap<ClientSurface, SurfaceInspectSummary> = HashMap::new();
    let mut truncated_tail = false;
    let mut tail_error = None;

    loop {
        match reader.next_record() {
            Ok(Some(record)) => {
                total_records += 1;
                let ts = record.timestamp_ns();
                first_ts.get_or_insert(ts);
                last_ts = last_ts.max(ts);

                match record {
                    WireTraceRecord::TileFrame {
                        wire_bytes,
                        header,
                        tiles,
                        ..
                    } => {
                        tile_frames += 1;
                        total_wire_bytes += wire_bytes;
                        accumulate_tile_frame_metrics(
                            &header,
                            &tiles,
                            &mut per_tile_counts,
                            &mut per_tile_wire_bytes,
                        );
                        let key = ClientSurface {
                            client: header.client,
                            surface: header.surface,
                        };
                        let entry =
                            surface_map
                                .entry(key)
                                .or_insert_with(|| SurfaceInspectSummary {
                                    client_id: header.client.0,
                                    surface_id: header.surface.0,
                                    tile_frames: 0,
                                    video_frames: 0,
                                    surface_seeds: 0,
                                    wire_bytes: 0,
                                    last_size: None,
                                });
                        entry.tile_frames += 1;
                        entry.wire_bytes += wire_bytes;
                        entry.last_size = Some([header.metadata.width, header.metadata.height]);
                    },
                    WireTraceRecord::VideoFrame {
                        wire_bytes, frame, ..
                    } => {
                        video_frames += 1;
                        total_wire_bytes += wire_bytes;
                        per_tile_counts.av1 += 1;
                        per_tile_wire_bytes.av1 += wire_bytes;
                        let key = ClientSurface {
                            client: frame.client,
                            surface: frame.surface,
                        };
                        let entry =
                            surface_map
                                .entry(key)
                                .or_insert_with(|| SurfaceInspectSummary {
                                    client_id: frame.client.0,
                                    surface_id: frame.surface.0,
                                    tile_frames: 0,
                                    video_frames: 0,
                                    surface_seeds: 0,
                                    wire_bytes: 0,
                                    last_size: None,
                                });
                        entry.video_frames += 1;
                        entry.wire_bytes += wire_bytes;
                        entry.last_size = Some([frame.metadata.width, frame.metadata.height]);
                    },
                    WireTraceRecord::SurfaceSeed {
                        client,
                        surface,
                        metadata,
                        ..
                    } => {
                        surface_seeds += 1;
                        let key = ClientSurface { client, surface };
                        let entry =
                            surface_map
                                .entry(key)
                                .or_insert_with(|| SurfaceInspectSummary {
                                    client_id: client.0,
                                    surface_id: surface.0,
                                    tile_frames: 0,
                                    video_frames: 0,
                                    surface_seeds: 0,
                                    wire_bytes: 0,
                                    last_size: None,
                                });
                        entry.surface_seeds += 1;
                        entry.last_size = Some([metadata.width, metadata.height]);
                    },
                    WireTraceRecord::ResetTileCache { .. } => {
                        cache_resets += 1;
                    },
                    WireTraceRecord::SurfaceDestroyed { .. } => {
                        surfaces_destroyed += 1;
                    },
                }
            },
            Ok(None) => break,
            Err(err) if tolerant_eof => {
                truncated_tail = true;
                tail_error = Some(err.to_string());
                break;
            },
            Err(err) => return Err(err),
        }
    }

    let mut surfaces: Vec<SurfaceInspectSummary> = surface_map.into_values().collect();
    surfaces.sort_unstable_by_key(|s| (s.client_id, s.surface_id));
    let duration_ms = first_ts.map_or(0.0, |first| {
        last_ts.saturating_sub(first) as f64 / 1_000_000.0
    });

    Ok(TraceInspectReport {
        header: header_summary,
        tile_frames,
        video_frames,
        surface_seeds,
        cache_resets,
        surfaces_destroyed,
        total_records,
        duration_ms,
        total_wire_bytes,
        per_tile_counts,
        per_tile_wire_bytes,
        surfaces,
        truncated_tail,
        tail_error,
    })
}

/// Configuration for [`reencode_trace`] offline codec / tile-cache A/B
/// benchmarking.
#[derive(Debug, Clone)]
pub struct ReencodeConfig {
    pub mode: CompressionMode,
    pub tile_cache_l2_config: TileCacheConfig,
    pub tile_cache_l1_bytes: Option<usize>,
    pub threads: Option<usize>,
}

/// Side-by-side comparison report produced by [`reencode_trace`].
#[derive(Debug, Clone, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct ReencodeReport {
    pub frames: u64,
    pub unchanged_frames: u64,
    pub recorded_total_bytes: u64,
    pub reencoded_total_bytes: u64,
    pub recorded_bytes_per_frame: f64,
    pub reencoded_bytes_per_frame: f64,
    pub delta_pct: f64,
    pub enc_ms_per_frame: f64,
    pub dec_ms_per_frame: f64,
    pub tile_cache_hits: u64,
    pub tile_cache_misses: u64,
    pub tile_cache_puts: u64,
    pub tile_cache_evictions: u64,
    pub lossless_parity_ok: bool,
    pub mode: CompressionMode,
    pub tile_cache_l2_budget_bytes: u32,
    pub tile_cache_l2_max_slots: u32,
}

fn is_solid_only_tile(tile: &CompressedTile) -> bool {
    matches!(tile.payload, TilePayload::Leaf(LeafPayload::Solid(_)))
}

/// Reconstructs the exact raw frame sequence per surface from `reader`,
/// re-encodes each surface sequence through `ShardingCompressor` +
/// `ShadowBuffer` + `ServerTileCache` under `config`, decodes back through
/// `ShardingDecompressor` + `ClientTileCache` to check pixel-hash parity, and
/// reports side-by-side size, timing, and tile-cache metrics.
#[instrument(skip_all, level = "debug")]
pub fn reencode_trace<R: Read>(
    reader: &mut WireTraceReader<R>,
    config: ReencodeConfig,
) -> Result<ReencodeReport> {
    config.tile_cache_l2_config.validate().location(loc!())?;
    let threads = resolve_worker_threads(config.threads)?;
    let trace_header = reader.header().clone();
    let l1_bytes = config
        .tile_cache_l1_bytes
        .unwrap_or_else(|| usize::try_from(trace_header.tile_cache_l1_bytes).unwrap_or(usize::MAX));

    let mut replayer = WireTraceReplayer::new(
        trace_header,
        ReplayConfig {
            threads: Some(threads.get()),
            tile_cache_l1_bytes: config.tile_cache_l1_bytes,
        },
    )?;

    let mut compressor = ShardingCompressor::new(threads, 1).location(loc!())?;
    let mut reencode_decompressor = ShardingDecompressor::new(threads).location(loc!())?;
    let cache_enabled = config.tile_cache_l2_config.is_enabled();
    let mut server_cache = ServerTileCache::with_config(config.tile_cache_l2_config);
    let mut client_cache = ClientTileCache::with_budgets(l1_bytes, config.tile_cache_l2_config);
    let mut shadows: HashMap<ClientSurface, (BufferMetadata, ShadowBuffer)> = HashMap::new();
    let mut decoded_canvases: HashMap<ClientSurface, ReplayedCanvas> = HashMap::new();

    let mut frames = 0u64;
    let mut unchanged_frames = 0u64;
    let mut recorded_total_bytes = 0u64;
    let mut reencoded_total_bytes = 0u64;
    let mut enc_elapsed = Duration::ZERO;
    let mut dec_elapsed = Duration::ZERO;
    let mut tile_cache_hits = 0u64;
    let mut tile_cache_misses = 0u64;
    let mut tile_cache_puts = 0u64;
    let mut total_evictions = 0u64;
    let mut lossless_parity_ok = true;

    while let Some(record) = reader.next_record().location(loc!())? {
        match &record {
            WireTraceRecord::SurfaceDestroyed {
                client, surface, ..
            } => {
                let key = ClientSurface {
                    client: *client,
                    surface: *surface,
                };
                shadows.remove(&key);
                decoded_canvases.remove(&key);
                replayer.replay_record(record, &mut |_| Ok(()))?;
                continue;
            },
            WireTraceRecord::ResetTileCache { .. } => {
                total_evictions += server_cache.evictions();
                server_cache.clear();
                client_cache.clear();
                replayer.replay_record(record, &mut |_| Ok(()))?;
                continue;
            },
            WireTraceRecord::SurfaceSeed {
                client,
                surface,
                metadata,
                zstd_bgra,
                ..
            } => {
                let expected_bytes = validate_seed_metadata(*metadata)?;
                let raw = decode_surface_seed_bgra(zstd_bgra, expected_bytes)?;
                let key = ClientSurface {
                    client: *client,
                    surface: *surface,
                };
                let mut shadow = ShadowBuffer::new();
                let bp = BufferPointer::from_slice(&raw);
                let _snapshot = filtering::snapshot_full_frame(
                    bp,
                    *metadata,
                    config.mode,
                    &mut shadow,
                    None,
                    &mut compressor,
                );
                shadows.insert(key, (*metadata, shadow));

                let mut pixels = vec![Vec4u8(0, 0, 0, 0); expected_bytes / 4];
                bytemuck::cast_slice_mut::<Vec4u8, u8>(&mut pixels).copy_from_slice(&raw);
                decoded_canvases.insert(
                    key,
                    ReplayedCanvas {
                        metadata: *metadata,
                        pixels,
                    },
                );
                replayer.replay_record(record, &mut |_| Ok(()))?;
                continue;
            },
            WireTraceRecord::TileFrame { .. } | WireTraceRecord::VideoFrame { .. } => {},
        }

        replayer.replay_record(record, &mut |frame| {
            frames += 1;
            recorded_total_bytes += frame.wire_bytes;
            let key = ClientSurface {
                client: frame.client,
                surface: frame.surface,
            };
            let bp = BufferPointer::from_slice(frame.pixels);
            let mut stream_opt = None;

            let enc_start = Instant::now();
            let reuse_shadow = shadows
                .get(&key)
                .is_some_and(|(meta, _)| *meta == frame.metadata);
            if reuse_shadow {
                let (_, shadow) = shadows
                    .get_mut(&key)
                    .expect("checked shadow presence above");
                let inc = filtering::filter_and_compress_incremental_streaming(
                    bp,
                    frame.client,
                    frame.surface,
                    frame.metadata,
                    config.mode,
                    None,
                    shadow,
                    cache_enabled.then_some(&mut server_cache),
                    &mut compressor,
                    |stream| {
                        stream_opt = Some(stream);
                    },
                );
                if inc.is_unchanged() {
                    unchanged_frames += 1;
                }
            } else {
                let mut shadow = ShadowBuffer::new();
                filtering::filter_and_compress_full_streaming(
                    bp,
                    frame.client,
                    frame.surface,
                    frame.metadata,
                    config.mode,
                    Some(&mut shadow),
                    cache_enabled.then_some(&mut server_cache),
                    &mut compressor,
                    |stream| {
                        stream_opt = Some(stream);
                    },
                );
                shadows.insert(key, (frame.metadata, shadow));
            }
            let encoded_opt = stream_opt.map(|stream| {
                let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
                (stream.header, tiles)
            });
            enc_elapsed += enc_start.elapsed();

            if let Some((hdr, tiles)) = encoded_opt {
                reencoded_total_bytes += tile_frame_wire_bytes(&hdr, &tiles);
                for tile in &tiles {
                    if matches!(tile.payload, TilePayload::CacheHit(_)) {
                        tile_cache_hits += 1;
                    } else if tile.cache_put.is_some() {
                        tile_cache_puts += 1;
                        tile_cache_misses += 1;
                    } else if !is_solid_only_tile(tile) {
                        tile_cache_misses += 1;
                    }
                }

                let width = frame.metadata.width as usize;
                let height = frame.metadata.height as usize;
                let packed_stride = width * 4;
                let pixel_count = width * height;
                let is_incremental = hdr.incremental || !hdr.copy_rects.is_empty();
                let canvas = decoded_canvases
                    .entry(key)
                    .or_insert_with(|| ReplayedCanvas {
                        metadata: frame.metadata,
                        pixels: vec![Vec4u8(0, 0, 0, 0); pixel_count],
                    });
                if !is_incremental {
                    if canvas.pixels.len() != pixel_count {
                        canvas.pixels.resize(pixel_count, Vec4u8(0, 0, 0, 0));
                    }
                    canvas.metadata = frame.metadata;
                }

                let dec_start = Instant::now();
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut canvas.pixels);
                if is_incremental && !hdr.copy_rects.is_empty() {
                    filtering::apply_copy_rects_in_place_parallel(
                        dst_bytes,
                        packed_stride,
                        &hdr.copy_rects,
                        &mut reencode_decompressor,
                    );
                }
                filtering::decompress_and_unfilter_tiles_with_stride(
                    &hdr,
                    &tiles,
                    &mut reencode_decompressor,
                    dst_bytes,
                    packed_stride,
                    cache_enabled.then_some(&mut client_cache),
                )
                .location(loc!())?;
                dec_elapsed += dec_start.elapsed();

                let decoded_hash = fnv1a_64(bytemuck::cast_slice(&canvas.pixels));
                if decoded_hash != frame.frame_hash {
                    lossless_parity_ok = false;
                }
            } else if let Some(canvas) = decoded_canvases.get(&key) {
                let decoded_hash = fnv1a_64(bytemuck::cast_slice(&canvas.pixels));
                if decoded_hash != frame.frame_hash {
                    lossless_parity_ok = false;
                }
            }
            Ok(())
        })?;
    }

    total_evictions += server_cache.evictions();
    let (recorded_bpf, reencoded_bpf, enc_ms_pf, dec_ms_pf) = if frames > 0 {
        let f = frames as f64;
        (
            recorded_total_bytes as f64 / f,
            reencoded_total_bytes as f64 / f,
            enc_elapsed.as_secs_f64() * 1000.0 / f,
            dec_elapsed.as_secs_f64() * 1000.0 / f,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let delta_pct = if recorded_total_bytes > 0 {
        ((reencoded_total_bytes as f64 - recorded_total_bytes as f64) / recorded_total_bytes as f64)
            * 100.0
    } else {
        0.0
    };

    Ok(ReencodeReport {
        frames,
        unchanged_frames,
        recorded_total_bytes,
        reencoded_total_bytes,
        recorded_bytes_per_frame: recorded_bpf,
        reencoded_bytes_per_frame: reencoded_bpf,
        delta_pct,
        enc_ms_per_frame: enc_ms_pf,
        dec_ms_per_frame: dec_ms_pf,
        tile_cache_hits,
        tile_cache_misses,
        tile_cache_puts,
        tile_cache_evictions: total_evictions,
        lossless_parity_ok,
        mode: config.mode,
        tile_cache_l2_budget_bytes: config.tile_cache_l2_config.l2_budget_bytes,
        tile_cache_l2_max_slots: config.tile_cache_l2_config.max_slots,
    })
}

#[cfg(test)]
#[path = "wire_trace_tests.rs"]
mod tests;

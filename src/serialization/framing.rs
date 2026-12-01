// Copyright 2025 Google LLC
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

use std::convert::TryInto;
use std::fmt;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::str::FromStr;

use crossbeam_channel::Receiver;
use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
use rkyv::util::AlignedVec;
use static_assertions::const_assert;
use zstd::bulk::Compressor;
use zstd::bulk::Decompressor;
use zstd::zstd_safe;

use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;

const_assert!(mem::size_of::<usize>() >= mem::size_of::<u32>());

/// Minimum allowed JPEG quality for [`CompressionMode::Hybrid`].
pub const MIN_JPEG_QUALITY: u8 = 1;

/// Maximum allowed JPEG quality for [`CompressionMode::Hybrid`].
pub const MAX_JPEG_QUALITY: u8 = 100;

/// Default JPEG quality for [`CompressionMode::Hybrid`].
pub const DEFAULT_JPEG_QUALITY: u8 = 90;

/// Chroma subsampling mode for lossy TurboJPEG tiles in hybrid compression.
#[derive(
    Archive,
    Deserialize,
    Serialize,
    serde_derive::Deserialize,
    serde_derive::Serialize,
    Debug,
    Copy,
    Clone,
    Eq,
    PartialEq,
    Hash,
    Default,
)]
pub enum JpegSubsamp {
    #[default]
    Sub444,
    Sub422,
    Sub420,
}

impl From<JpegSubsamp> for turbojpeg::Subsamp {
    fn from(subsamp: JpegSubsamp) -> Self {
        match subsamp {
            JpegSubsamp::Sub444 => Self::None,
            JpegSubsamp::Sub422 => Self::Sub2x1,
            JpegSubsamp::Sub420 => Self::Sub2x2,
        }
    }
}

impl fmt::Display for JpegSubsamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sub444 => "444",
            Self::Sub422 => "422",
            Self::Sub420 => "420",
        })
    }
}

impl FromStr for JpegSubsamp {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "444" => Ok(Self::Sub444),
            "422" => Ok(Self::Sub422),
            "420" => Ok(Self::Sub420),
            _ => bail!("invalid JPEG subsampling {s:?}: expected \"444\", \"422\", or \"420\""),
        }
    }
}

/// Client-selected frame compression mode negotiated over [`crate::serialization::Event::SetCompressionMode`].
#[derive(
    Archive,
    Deserialize,
    Serialize,
    serde_derive::Deserialize,
    serde_derive::Serialize,
    Debug,
    Copy,
    Clone,
    Eq,
    PartialEq,
    Default,
)]
pub enum CompressionMode {
    #[default]
    Lossless,
    Hybrid {
        quality: u8,
        subsamp: JpegSubsamp,
    },
}

impl CompressionMode {
    pub const fn hybrid_default() -> Self {
        Self::Hybrid {
            quality: DEFAULT_JPEG_QUALITY,
            subsamp: JpegSubsamp::Sub444,
        }
    }

    pub fn validate(self) -> Result<()> {
        match self {
            Self::Lossless => Ok(()),
            Self::Hybrid { quality, .. } => {
                if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&quality) {
                    bail!(
                        "invalid JPEG quality {quality}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
                    );
                }
                Ok(())
            },
        }
    }
}

/// Nominal 2D tile width in pixels.
pub const TILE_W: usize = 256;

/// Nominal 2D tile height in pixels.
pub const TILE_H: usize = 256;

/// Sub-tile quadrant width in pixels for incremental dirty-region skipping.
pub const SUBTILE_W: usize = 128;

/// Sub-tile quadrant height in pixels for incremental dirty-region skipping.
pub const SUBTILE_H: usize = 128;

/// Maximum pixels in any self-contained L2-resident tile (`256 * 256 = 65,536`,
/// `192 KiB` packed 3-byte `SubGreen(BGR)` payload).
pub const TILE_PIXELS: usize = TILE_W * TILE_H;

/// Upper bound on planned tiles in a single [`RawBufferHeader`] (covers 8K
/// down to `16x16` tiles while capping header memory at `<= 4 MiB`).
pub const MAX_FRAME_TILES: usize = 262_144;

/// Default client-local raw L1 tile cache budget in MiB (`256 MiB`, populated
/// lazily on L2 cache hits; `0` disables L1).
pub const DEFAULT_TILE_CACHE_L1_MIB: u32 = 256;

/// Default connection-wide compressed S3-FIFO L2 tile cache budget in MiB
/// (`256 MiB`; `0` disables the tile cache).
pub const DEFAULT_TILE_CACHE_L2_MIB: u32 = 256;

/// Hard upper bound on client-local raw L1 tile cache size in MiB (`4 GiB`).
pub const MAX_TILE_CACHE_L1_MIB: u32 = 4096;

/// Hard upper bound on negotiated compressed L2 tile cache size in MiB (`1 GiB`).
pub const MAX_TILE_CACHE_L2_MIB: u32 = 1024;

/// Default client-local raw L1 tile cache budget in bytes (`256 MiB`).
pub const DEFAULT_TILE_CACHE_L1_BYTES: usize = DEFAULT_TILE_CACHE_L1_MIB as usize * 1024 * 1024;

/// Default compressed S3-FIFO L2 tile cache budget in bytes (`256 MiB`).
pub const DEFAULT_TILE_CACHE_L2_BYTES: usize = DEFAULT_TILE_CACHE_L2_MIB as usize * 1024 * 1024;

/// Hard upper bound on client-local raw L1 tile cache budget in bytes (`4 GiB`).
pub const MAX_TILE_CACHE_L1_BYTES: usize = MAX_TILE_CACHE_L1_MIB as usize * 1024 * 1024;

/// Hard upper bound on negotiated compressed L2 tile cache budget in bytes (`1 GiB`).
pub const MAX_TILE_CACHE_L2_BYTES: usize = MAX_TILE_CACHE_L2_MIB as usize * 1024 * 1024;

/// Hard upper bound on live L2 tile cache slots (`262,144` slots, allowing a
/// `256 MiB`..=`1 GiB` compressed L2 cache to store tens of thousands of tiles).
pub const MAX_TILE_CACHE_SLOTS: usize = 262_144;

/// Maximum number of `CachePut` slots admitted in a single frame (covers up to
/// 16K frames while bounding the per-frame headroom `slot_id` range).
pub const MAX_FRAME_CACHE_PUTS: usize = 8192;

/// Hard upper bound on wire `slot_id` values (`live slots + per-frame headroom`),
/// enforced before indexing or growing cache tables on untrusted wire streams.
pub const MAX_WIRE_TILE_CACHE_SLOTS: usize = MAX_TILE_CACHE_SLOTS + MAX_FRAME_CACHE_PUTS;

/// Fixed deterministic per-slot metadata byte charge added to every L2 entry's
/// compressed payload size so tiny payloads still account for slot overhead.
pub const L2_SLOT_OVERHEAD_BYTES: usize = 128;

const_assert!(MAX_WIRE_TILE_CACHE_SLOTS <= (1 << 21));

/// Negotiated connection-wide compressed S3-FIFO L2 tile cache configuration
/// sent from `wprsc` to `wprsd` via [`crate::serialization::Event::SetTileCacheConfig`]
/// and echoed on in-band [`RawBufferHeader::reset_tile_cache`] resets.
#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct TileCacheConfig {
    pub l2_budget_bytes: u32,
    pub max_slots: u32,
}

impl TileCacheConfig {
    pub const DISABLED: Self = Self {
        l2_budget_bytes: 0,
        max_slots: 0,
    };

    pub const DEFAULT: Self = Self {
        l2_budget_bytes: DEFAULT_TILE_CACHE_L2_BYTES as u32,
        max_slots: Self::default_max_slots(DEFAULT_TILE_CACHE_L2_BYTES) as u32,
    };

    /// Computes the default live L2 slot cap for `l2_budget_bytes` (`~2 KiB`
    /// average minimum tile granularity, bounded to `[64, MAX_TILE_CACHE_SLOTS]`).
    #[inline]
    pub const fn default_max_slots(l2_budget_bytes: usize) -> usize {
        if l2_budget_bytes == 0 {
            return 0;
        }
        let est = l2_budget_bytes / 2048;
        if est < 64 {
            64
        } else if est > MAX_TILE_CACHE_SLOTS {
            MAX_TILE_CACHE_SLOTS
        } else {
            est
        }
    }

    #[inline]
    pub const fn from_l2_bytes(l2_budget_bytes: usize) -> Self {
        let clamped = if l2_budget_bytes > MAX_TILE_CACHE_L2_BYTES {
            MAX_TILE_CACHE_L2_BYTES
        } else {
            l2_budget_bytes
        };
        if clamped == 0 {
            Self::DISABLED
        } else {
            Self {
                l2_budget_bytes: clamped as u32,
                max_slots: Self::default_max_slots(clamped) as u32,
            }
        }
    }

    pub fn new(l2_budget_bytes: u32, max_slots: u32) -> Result<Self> {
        let cfg = Self {
            l2_budget_bytes,
            max_slots,
        };
        cfg.validate().location(loc!())?;
        Ok(cfg)
    }

    pub fn validate(self) -> Result<()> {
        if self.l2_budget_bytes == 0 {
            if self.max_slots != 0 {
                bail!(
                    "invalid TileCacheConfig: l2_budget_bytes=0 requires max_slots=0 (got {})",
                    self.max_slots
                );
            }
            return Ok(());
        }
        if self.l2_budget_bytes as usize > MAX_TILE_CACHE_L2_BYTES {
            bail!(
                "invalid TileCacheConfig l2_budget_bytes {} exceeds MAX_TILE_CACHE_L2_BYTES ({MAX_TILE_CACHE_L2_BYTES})",
                self.l2_budget_bytes
            );
        }
        if self.max_slots == 0 || self.max_slots as usize > MAX_TILE_CACHE_SLOTS {
            bail!(
                "invalid TileCacheConfig max_slots {}: expected 1..={MAX_TILE_CACHE_SLOTS}",
                self.max_slots
            );
        }
        Ok(())
    }

    /// Sanitizes an untrusted client-supplied [`TileCacheConfig`] into valid
    /// server bounds (`0` on either field disables the cache).
    #[inline]
    pub const fn clamped(self) -> Self {
        if self.l2_budget_bytes == 0 || self.max_slots == 0 {
            return Self::DISABLED;
        }
        let l2 = if self.l2_budget_bytes as usize > MAX_TILE_CACHE_L2_BYTES {
            MAX_TILE_CACHE_L2_BYTES as u32
        } else {
            self.l2_budget_bytes
        };
        let slots = if self.max_slots as usize > MAX_TILE_CACHE_SLOTS {
            MAX_TILE_CACHE_SLOTS as u32
        } else {
            self.max_slots
        };
        Self {
            l2_budget_bytes: l2,
            max_slots: slots,
        }
    }

    #[inline]
    pub const fn is_enabled(self) -> bool {
        self.l2_budget_bytes > 0 && self.max_slots > 0
    }

    /// Maximum `CachePut` tiles permitted in a single frame for this config.
    #[inline]
    pub const fn max_frame_puts(self) -> usize {
        if !self.is_enabled() {
            0
        } else if (self.max_slots as usize) < MAX_FRAME_CACHE_PUTS {
            self.max_slots as usize
        } else {
            MAX_FRAME_CACHE_PUTS
        }
    }

    /// Exclusive upper bound on wire `slot_id`s (`live slots + per-frame headroom`).
    #[inline]
    pub const fn slot_id_limit(self) -> usize {
        if !self.is_enabled() {
            0
        } else {
            self.max_slots as usize + self.max_frame_puts()
        }
    }

    /// S3-FIFO `Small` FIFO target byte cap (`10%` of `l2_budget_bytes`, at least 1 B).
    #[inline]
    pub const fn small_budget_bytes(self) -> usize {
        if !self.is_enabled() {
            0
        } else {
            let ten_pct = self.l2_budget_bytes as usize / 10;
            if ten_pct == 0 { 1 } else { ten_pct }
        }
    }
}

impl Default for TileCacheConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Which region of a cached tile slot a [`TilePayload::CacheHit`] copies.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum CacheHitRegion {
    /// Entire cached tile (`rect.w == slot.w && rect.h == slot.h`).
    Full = 0,
    /// Top-left `<= 128x128` quadrant of a cached splittable tile.
    TopLeft = 1,
    /// Top-right `<= 128x128` quadrant of a cached tile with `slot.w > 128`.
    TopRight = 2,
    /// Bottom-left `<= 128x128` quadrant of a cached tile with `slot.h > 128`.
    BottomLeft = 3,
    /// Bottom-right `<= 128x128` quadrant of a cached tile with `slot.w > 128 && slot.h > 128`.
    BottomRight = 4,
}

const CACHE_REGION_SHIFT: u32 = 21;
const CACHE_SLOT_MASK: u32 = (1u32 << CACHE_REGION_SHIFT) - 1;

/// Admission metadata carried by a `CachePut` [`CompressedTile`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct CachePut {
    pub slot_id: u32,
    /// When `true`, S3-FIFO admits this tile directly into `Main` (ghost hit on
    /// `wprsd`); otherwise into `Small`.
    pub admit_main: bool,
}

impl CachePut {
    #[inline]
    pub const fn small(slot_id: u32) -> Self {
        Self {
            slot_id,
            admit_main: false,
        }
    }

    #[inline]
    pub const fn main(slot_id: u32) -> Self {
        Self {
            slot_id,
            admit_main: true,
        }
    }
}

/// Compact wire reference to a cached tile slot (or one of its `128x128`
/// quadrants), packed into 24 bits (`21`-bit `slot_id` + `3`-bit `region`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct CacheHitRef {
    pub slot_id: u32,
    pub region: CacheHitRegion,
}

impl CacheHitRef {
    #[inline]
    pub fn to_u24(self) -> Result<u32> {
        if self.slot_id as usize >= MAX_WIRE_TILE_CACHE_SLOTS {
            bail!(
                "tile cache slot_id {} out of range (max {MAX_WIRE_TILE_CACHE_SLOTS})",
                self.slot_id
            );
        }
        Ok(self.slot_id | (u32::from(self.region as u8) << CACHE_REGION_SHIFT))
    }

    #[inline]
    pub fn from_u24(raw: u32) -> Result<Self> {
        if raw > 0x00FF_FFFF {
            bail!("CacheHitRef raw value {raw:#010x} exceeds 24 bits");
        }
        let region_bits = raw >> CACHE_REGION_SHIFT;
        let region = match region_bits {
            0 => CacheHitRegion::Full,
            1 => CacheHitRegion::TopLeft,
            2 => CacheHitRegion::TopRight,
            3 => CacheHitRegion::BottomLeft,
            4 => CacheHitRegion::BottomRight,
            _ => bail!("invalid CacheHitRef region bits: {region_bits} (raw={raw:#08x})"),
        };
        let slot_id = raw & CACHE_SLOT_MASK;
        if slot_id as usize >= MAX_WIRE_TILE_CACHE_SLOTS {
            bail!("tile cache slot_id {slot_id} out of range (max {MAX_WIRE_TILE_CACHE_SLOTS})");
        }
        Ok(Self { slot_id, region })
    }

    /// Validates that `self` is compatible with destination tile `rect`.
    #[inline]
    pub fn validate_for_rect(self, rect: TileRect) -> Result<()> {
        if self.slot_id as usize >= MAX_WIRE_TILE_CACHE_SLOTS {
            bail!(
                "tile cache slot_id {} out of range (max {MAX_WIRE_TILE_CACHE_SLOTS})",
                self.slot_id
            );
        }
        if self.region != CacheHitRegion::Full
            && (rect.w > SUBTILE_W as u32 || rect.h > SUBTILE_H as u32)
        {
            bail!(
                "quadrant CacheHitRegion::{:?} incompatible with tile rect {rect:?}",
                self.region
            );
        }
        Ok(())
    }
}

#[inline]
fn write_u24<W: Write>(val: u32, stream: &mut W) -> Result<()> {
    debug_assert!(val <= 0x00FF_FFFF);
    let b = val.to_be_bytes();
    stream.write_all(&b[1..4]).location(loc!())
}

#[inline]
fn read_u24<R: Read>(stream: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    stream.read_exact(&mut b[1..4]).location(loc!())?;
    Ok(u32::from_be_bytes(b))
}

/// Returns the exact bitpacked index byte length for `n_pixels` pixels indexed
/// into an `n_colors`-entry palette (`1`/`2`/`4`/`8` bpp for `2`/`3..=4`/
/// `5..=16`/`17..=256` colors).
#[inline]
pub(crate) fn packed_palette_indices_len(n_pixels: usize, n_colors: usize) -> usize {
    if n_colors <= 1 {
        0
    } else if n_colors <= 2 {
        n_pixels.div_ceil(8)
    } else if n_colors <= 4 {
        n_pixels.div_ceil(4)
    } else if n_colors <= 16 {
        n_pixels.div_ceil(2)
    } else {
        n_pixels
    }
}

pub trait Framed: Sized {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()>;
    fn framed_read<R: Read>(stream: &mut R) -> Result<Self>;
}

impl Framed for u8 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        stream.write_all(&self.to_be_bytes()).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let mut buf = [0u8; mem::size_of::<Self>()];
        stream.read_exact(&mut buf).location(loc!())?;
        Ok(Self::from_be_bytes(buf))
    }
}

impl Framed for u16 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        stream.write_all(&self.to_be_bytes()).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let mut buf = [0u8; mem::size_of::<Self>()];
        stream.read_exact(&mut buf).location(loc!())?;
        Ok(Self::from_be_bytes(buf))
    }
}

impl Framed for u32 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        stream.write_all(&self.to_be_bytes()).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let mut buf = [0u8; mem::size_of::<Self>()];
        stream.read_exact(&mut buf).location(loc!())?;
        Ok(Self::from_be_bytes(buf))
    }
}

impl Framed for usize {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u32::try_from(*self)
            .context(loc!(), "framed usize exceeds u32::MAX")?
            .framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        u32::framed_read(stream).map(|u| u.try_into().unwrap())
    }
}

fn read_exact_vec_with_cap<R: Read>(
    stream: &mut R,
    len: usize,
    initial_cap: usize,
) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(initial_cap);
    let read = stream
        .take(len as u64)
        .read_to_end(&mut buf)
        .location(loc!())?;
    if read != len {
        bail!("unexpected EOF reading framed bytes: expected {len} bytes, got {read}");
    }
    Ok(buf)
}

/// Reads an exact known `len` bytes from `stream` into an exact-capacity
/// `Vec<u8>` without zero-filling or reallocating.
///
/// Callers must enforce a tight per-tile upper bound on `len` before calling
/// (for unbounded lengths from untrusted streams, use `read_exact_vec_capped`).
fn read_exact_vec<R: Read>(stream: &mut R, len: usize) -> Result<Vec<u8>> {
    read_exact_vec_with_cap(stream, len, len)
}

/// Reads an exact known `len` bytes from `stream`, capping initial capacity so
/// truncated streams with unbounded length headers cannot trigger oversized
/// pre-allocations.
fn read_exact_vec_capped<R: Read>(stream: &mut R, len: usize) -> Result<Vec<u8>> {
    read_exact_vec_with_cap(stream, len, len.min(TILE_PIXELS))
}

/// Reads a `u32`-length-prefixed byte vector after enforcing `len <= max_len`
/// before allocating.
fn read_bounded_vec<R: Read>(stream: &mut R, max_len: usize) -> Result<Vec<u8>> {
    let len = u32::framed_read(stream).location(loc!())? as usize;
    if len > max_len {
        bail!("framed payload length {len} exceeds maximum {max_len}");
    }
    read_exact_vec(stream, len)
}

impl Framed for Vec<u8> {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.len().framed_write(stream).location(loc!())?;
        stream.write_all(self).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let len = u32::framed_read(stream).location(loc!())? as usize;
        read_exact_vec_capped(stream, len)
    }
}

impl Framed for String {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        let bytes = self.as_bytes();
        bytes.len().framed_write(stream).location(loc!())?;
        stream.write_all(bytes).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let bytes = Vec::<u8>::framed_read(stream).location(loc!())?;
        Self::from_utf8(bytes).location(loc!())
    }
}

/// Maximum payload size sent uncompressed by [`ObjectCompressor`] and accepted
/// on raw frames (`tag == 0`) by [`ObjectDecompressor`] (wire-format contract;
/// ~1 Gbps breakeven for serial level-1 object framing).
const MAX_RAW_OBJECT_BYTES: usize = 4096;

pub struct ObjectCompressor {
    compressor: Compressor<'static>,
    zstd_scratch: Vec<u8>,
}

impl ObjectCompressor {
    pub fn new(compression_level: i32) -> Result<Self> {
        Ok(Self {
            compressor: Compressor::new(compression_level).location(loc!())?,
            zstd_scratch: Vec::new(),
        })
    }

    pub fn write_framed<W: Write>(&mut self, data: &[u8], stream: &mut W) -> Result<usize> {
        data.len().framed_write(stream).location(loc!())?;
        if data.len() > MAX_RAW_OBJECT_BYTES {
            let bound = zstd_safe::compress_bound(data.len());
            self.zstd_scratch.clear();
            self.zstd_scratch.reserve(bound);
            let compressed_len = self
                .compressor
                .compress_to_buffer(data, &mut self.zstd_scratch)
                .location(loc!())?;
            1u8.framed_write(stream).location(loc!())?;
            compressed_len.framed_write(stream).location(loc!())?;
            stream
                .write_all(&self.zstd_scratch[..compressed_len])
                .location(loc!())?;
            Ok(compressed_len)
        } else {
            0u8.framed_write(stream).location(loc!())?;
            stream.write_all(data).location(loc!())?;
            Ok(data.len())
        }
    }
}

/// Resizes `buf` only when `len` exceeds the high-water mark (`AlignedVec::resize`
/// zero-fills newly grown bytes) so messages within the high-water mark slice
/// `&mut buf[..len]` without re-zeroing. Callers must validate `len` before
/// calling so a corrupt header cannot trigger multi-GiB allocations.
fn grow_output(buf: &mut AlignedVec, len: usize) -> &mut [u8] {
    if len > buf.len() {
        buf.resize(len, 0);
    }
    &mut buf[..len]
}

pub struct ObjectDecompressor {
    decompressor: Decompressor<'static>,
    compressed_scratch: Vec<u8>,
    output_buf: AlignedVec,
}

impl ObjectDecompressor {
    pub fn new() -> Result<Self> {
        Ok(Self {
            decompressor: Decompressor::new().location(loc!())?,
            compressed_scratch: Vec::new(),
            output_buf: AlignedVec::with_capacity(64 * 1024),
        })
    }

    #[instrument(skip_all, level = "debug")]
    pub fn read_framed_with<R: Read, T>(
        &mut self,
        stream: &mut R,
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let uncompressed_size = usize::framed_read(stream).location(loc!())?;
        let is_compressed = match u8::framed_read(stream).location(loc!())? {
            0 => false,
            1 => true,
            tag => bail!("invalid object compression tag: {tag}"),
        };

        let output_slice: &[u8] = if is_compressed {
            let compressed_len = usize::framed_read(stream).location(loc!())?;
            self.compressed_scratch.clear();
            let read = stream
                .take(compressed_len as u64)
                .read_to_end(&mut self.compressed_scratch)
                .location(loc!())?;
            if read != compressed_len {
                bail!(
                    "unexpected EOF reading compressed object: expected {compressed_len} bytes, got {read}"
                );
            }
            let frame_size = zstd_safe::get_frame_content_size(&self.compressed_scratch)
                .ok()
                .flatten();
            if frame_size != Some(uncompressed_size as u64) {
                bail!(
                    "zstd frame content size {frame_size:?} does not match header uncompressed_size {uncompressed_size}"
                );
            }
            let out = grow_output(&mut self.output_buf, uncompressed_size);
            // zstd enforces decoded length == `frameContentSize` (validated above).
            self.decompressor
                .decompress_to_buffer(&self.compressed_scratch, out)
                .location(loc!())?;
            out
        } else {
            if uncompressed_size > MAX_RAW_OBJECT_BYTES {
                bail!(
                    "uncompressed object length {uncompressed_size} exceeds MAX_RAW_OBJECT_BYTES ({MAX_RAW_OBJECT_BYTES})"
                );
            }
            let out = grow_output(&mut self.output_buf, uncompressed_size);
            stream.read_exact(out).location(loc!())?;
            out
        };

        f(output_slice)
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct RowBand {
    pub y0: u32,
    pub y1: u32,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

const TILE_RECT_LEN: usize = 16;

impl TileRect {
    /// Returns the pixel count if non-empty and within [`TILE_PIXELS`].
    #[inline]
    pub fn checked_pixels(self) -> Result<usize> {
        if self.w == 0 || self.h == 0 {
            bail!("empty TileRect: {self:?}");
        }
        let pixels = u64::from(self.w)
            .checked_mul(u64::from(self.h))
            .context(loc!(), "TileRect pixel count overflow")?;
        if pixels > TILE_PIXELS as u64 {
            bail!("TileRect {self:?} pixel count {pixels} exceeds TILE_PIXELS ({TILE_PIXELS})");
        }
        Ok(pixels as usize)
    }

    /// Validates that `self` is non-empty, within [`TILE_PIXELS`], and strictly
    /// inside `[0, width) x [0, height)` without integer overflow.
    #[inline]
    pub fn validate_in_bounds(self, width: u32, height: u32) -> Result<usize> {
        let pixels = self.checked_pixels().location(loc!())?;
        let x1 = self
            .x
            .checked_add(self.w)
            .context(loc!(), "TileRect x + w overflow")?;
        let y1 = self
            .y
            .checked_add(self.h)
            .context(loc!(), "TileRect y + h overflow")?;
        if x1 > width || y1 > height {
            bail!("TileRect {self:?} out of bounds for {width}x{height}");
        }
        Ok(pixels)
    }

    /// Returns `true` if `self` and `other` share at least one pixel.
    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        let ax0 = u64::from(self.x);
        let ax1 = ax0 + u64::from(self.w);
        let ay0 = u64::from(self.y);
        let ay1 = ay0 + u64::from(self.h);

        let bx0 = u64::from(other.x);
        let bx1 = bx0 + u64::from(other.w);
        let by0 = u64::from(other.y);
        let by1 = by0 + u64::from(other.h);

        ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
    }

    fn write_framed<W: Write>(self, stream: &mut W) -> Result<()> {
        let mut buf = [0u8; TILE_RECT_LEN];
        buf[0..4].copy_from_slice(&self.x.to_be_bytes());
        buf[4..8].copy_from_slice(&self.y.to_be_bytes());
        buf[8..12].copy_from_slice(&self.w.to_be_bytes());
        buf[12..16].copy_from_slice(&self.h.to_be_bytes());
        stream.write_all(&buf).location(loc!())
    }

    fn read_framed<R: Read>(stream: &mut R) -> Result<(Self, usize)> {
        let mut buf = [0u8; TILE_RECT_LEN];
        stream.read_exact(&mut buf).location(loc!())?;
        let rect = Self {
            x: u32::from_be_bytes(buf[0..4].try_into().unwrap()),
            y: u32::from_be_bytes(buf[4..8].try_into().unwrap()),
            w: u32::from_be_bytes(buf[8..12].try_into().unwrap()),
            h: u32::from_be_bytes(buf[12..16].try_into().unwrap()),
        };
        let pixels = rect.checked_pixels().location(loc!())?;
        Ok((rect, pixels))
    }
}

/// Maximum number of disjoint 2D [`CopyRect`] blits carried by a single
/// incremental frame.
pub const MAX_COPY_RECTS: usize = 4;

/// 2D pixel-copy blit region replayed before decoding incremental tiles.
///
/// Copies the `w x h` rectangle at `(src_x, src_y)` to `(dst_x, dst_y)` within
/// the surface buffer. Pure vertical scrolling is the special case
/// `src_x == dst_x` (`dx == 0, dy != 0`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct CopyRect {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub w: u32,
    pub h: u32,
}

const COPY_RECT_LEN: usize = 24;

impl CopyRect {
    /// Validates that `self` is non-empty, has non-zero displacement, and has
    /// both source and destination rectangles strictly inside
    /// `[0, buf_width) x [0, buf_height)` without integer overflow.
    #[inline]
    pub fn validate_in_bounds(self, buf_width: u32, buf_height: u32) -> Result<()> {
        if self.w == 0 || self.h == 0 {
            bail!("empty CopyRect: {self:?}");
        }
        if self.src_x == self.dst_x && self.src_y == self.dst_y {
            bail!("zero displacement in CopyRect: {self:?}");
        }
        let src_x1 = self
            .src_x
            .checked_add(self.w)
            .context(loc!(), "CopyRect src_x + w overflow")?;
        let src_y1 = self
            .src_y
            .checked_add(self.h)
            .context(loc!(), "CopyRect src_y + h overflow")?;
        let dst_x1 = self
            .dst_x
            .checked_add(self.w)
            .context(loc!(), "CopyRect dst_x + w overflow")?;
        let dst_y1 = self
            .dst_y
            .checked_add(self.h)
            .context(loc!(), "CopyRect dst_y + h overflow")?;
        if src_x1 > buf_width || src_y1 > buf_height || dst_x1 > buf_width || dst_y1 > buf_height {
            bail!("CopyRect {self:?} out of bounds for {buf_width}x{buf_height}");
        }
        Ok(())
    }

    /// Returns `true` when this blit is a pure vertical scroll (`dx == 0, dy != 0`).
    #[inline]
    pub const fn is_pure_vertical(self) -> bool {
        self.src_x == self.dst_x && self.src_y != self.dst_y
    }

    /// Returns `true` when this blit is a pure horizontal scroll (`dx != 0, dy == 0`).
    #[inline]
    pub const fn is_pure_horizontal(self) -> bool {
        self.src_x != self.dst_x && self.src_y == self.dst_y
    }

    /// Returns the horizontal displacement `dst_x - src_x`.
    #[inline]
    pub const fn dx(self) -> i64 {
        self.dst_x as i64 - self.src_x as i64
    }

    /// Returns the vertical displacement `dst_y - src_y`.
    #[inline]
    pub const fn dy(self) -> i64 {
        self.dst_y as i64 - self.src_y as i64
    }

    /// Returns the copied pixel area `w * h`.
    #[inline]
    pub const fn area(self) -> u64 {
        self.w as u64 * self.h as u64
    }

    /// Returns the source rectangle read by this blit as a 2D pixel rectangle
    /// (`w * h` may exceed [`TILE_PIXELS`]).
    #[inline]
    pub const fn src_rect(self) -> TileRect {
        TileRect {
            x: self.src_x,
            y: self.src_y,
            w: self.w,
            h: self.h,
        }
    }

    /// Returns the destination rectangle overwritten by this blit as a 2D pixel
    /// rectangle (`w * h` may exceed [`TILE_PIXELS`]).
    #[inline]
    pub const fn dst_rect(self) -> TileRect {
        TileRect {
            x: self.dst_x,
            y: self.dst_y,
            w: self.w,
            h: self.h,
        }
    }

    /// Returns the bounding box enclosing `src_rect U dst_rect`.
    ///
    /// Caller must have validated `self` via [`Self::validate_in_bounds`].
    #[inline]
    pub fn footprint(self) -> TileRect {
        let x0 = self.src_x.min(self.dst_x);
        let y0 = self.src_y.min(self.dst_y);
        let x1 = (self.src_x + self.w).max(self.dst_x + self.w);
        let y1 = (self.src_y + self.h).max(self.dst_y + self.h);
        TileRect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }

    /// Returns the destination rectangle in buffer-space damage coordinates.
    ///
    /// Caller must have validated `self` against a valid [`BufferMetadata`].
    #[inline]
    pub fn dst_damage_rect(self) -> Rectangle<i32> {
        Rectangle::new(
            self.dst_x as i32,
            self.dst_y as i32,
            self.w as i32,
            self.h as i32,
        )
    }

    fn write_framed<W: Write>(self, stream: &mut W) -> Result<()> {
        let mut buf = [0u8; COPY_RECT_LEN];
        buf[0..4].copy_from_slice(&self.src_x.to_be_bytes());
        buf[4..8].copy_from_slice(&self.src_y.to_be_bytes());
        buf[8..12].copy_from_slice(&self.dst_x.to_be_bytes());
        buf[12..16].copy_from_slice(&self.dst_y.to_be_bytes());
        buf[16..20].copy_from_slice(&self.w.to_be_bytes());
        buf[20..24].copy_from_slice(&self.h.to_be_bytes());
        stream.write_all(&buf).location(loc!())
    }

    fn read_framed<R: Read>(stream: &mut R) -> Result<Self> {
        let mut buf = [0u8; COPY_RECT_LEN];
        stream.read_exact(&mut buf).location(loc!())?;
        Ok(Self {
            src_x: u32::from_be_bytes(buf[0..4].try_into().unwrap()),
            src_y: u32::from_be_bytes(buf[4..8].try_into().unwrap()),
            dst_x: u32::from_be_bytes(buf[8..12].try_into().unwrap()),
            dst_y: u32::from_be_bytes(buf[12..16].try_into().unwrap()),
            w: u32::from_be_bytes(buf[16..20].try_into().unwrap()),
            h: u32::from_be_bytes(buf[20..24].try_into().unwrap()),
        })
    }
}

/// Validates a frame's [`CopyRect`] list: at most [`MAX_COPY_RECTS`] entries,
/// every entry valid and in-bounds for `buf_width x buf_height`, and pairwise
/// disjoint `(src_i U dst_i)` bounding-box footprints so multi-pane blits are
/// order-independent and parallel-safe.
pub fn validate_copy_rects(copy_rects: &[CopyRect], buf_width: u32, buf_height: u32) -> Result<()> {
    if copy_rects.len() > MAX_COPY_RECTS {
        bail!(
            "copy_rects len {} exceeds MAX_COPY_RECTS ({MAX_COPY_RECTS})",
            copy_rects.len()
        );
    }
    let mut footprints = [TileRect {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    }; MAX_COPY_RECTS];
    for (i, &cr) in copy_rects.iter().enumerate() {
        cr.validate_in_bounds(buf_width, buf_height)
            .location(loc!())?;
        let fp = cr.footprint();
        for (j, &prev_fp) in footprints[..i].iter().enumerate() {
            if fp.overlaps(prev_fp) {
                bail!(
                    "overlapping CopyRect footprints at indices {j} and {i}: {:?} vs {:?}",
                    copy_rects[j],
                    cr
                );
            }
        }
        footprints[i] = fp;
    }
    Ok(())
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RawBufferHeader {
    pub frame_seq: u64,
    pub client: ClientId,
    pub surface: WlSurfaceId,
    pub metadata: BufferMetadata,
    pub incremental: bool,
    pub copy_rects: Vec<CopyRect>,
    /// When `Some(cfg)`, `wprsc` resets its connection-wide tile cache in band
    /// to `cfg` (subject to `wprsc`'s configured local cap) before decoding any
    /// tiles in this frame.
    pub reset_tile_cache: Option<TileCacheConfig>,
    pub tile_rects: Vec<TileRect>,
}

const RAW_BUFFER_HEADER_LEN: usize = 42;
const HEADER_FLAG_INCREMENTAL: u8 = 0x01;
const HEADER_FLAG_COPY_RECTS: u8 = 0x02;
const HEADER_FLAG_RESET_TILE_CACHE: u8 = 0x04;
const HEADER_FLAGS_VALID: u8 =
    HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS | HEADER_FLAG_RESET_TILE_CACHE;

impl Framed for RawBufferHeader {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        if !self.copy_rects.is_empty() {
            if !self.incremental {
                bail!("non-incremental RawBufferHeader cannot carry CopyRects");
            }
            let width = u32::try_from(self.metadata.width)
                .context(loc!(), "negative BufferMetadata width")?;
            let height = u32::try_from(self.metadata.height)
                .context(loc!(), "negative BufferMetadata height")?;
            validate_copy_rects(&self.copy_rects, width, height).location(loc!())?;
        }
        if let Some(cfg) = self.reset_tile_cache {
            cfg.validate().location(loc!())?;
        }
        let n_tiles = u32::try_from(self.tile_rects.len())
            .context(loc!(), "tile_rects length exceeds u32::MAX")?;
        let mut flags = 0u8;
        if self.incremental {
            flags |= HEADER_FLAG_INCREMENTAL;
        }
        if !self.copy_rects.is_empty() {
            flags |= HEADER_FLAG_COPY_RECTS;
        }
        if self.reset_tile_cache.is_some() {
            flags |= HEADER_FLAG_RESET_TILE_CACHE;
        }
        let mut buf = [0u8; RAW_BUFFER_HEADER_LEN];
        buf[0..8].copy_from_slice(&self.frame_seq.to_be_bytes());
        buf[8..16].copy_from_slice(&self.client.0.to_be_bytes());
        buf[16..24].copy_from_slice(&self.surface.0.to_be_bytes());
        buf[24..28].copy_from_slice(&self.metadata.width.to_be_bytes());
        buf[28..32].copy_from_slice(&self.metadata.height.to_be_bytes());
        buf[32..36].copy_from_slice(&self.metadata.stride.to_be_bytes());
        buf[36] = match self.metadata.format {
            BufferFormat::Argb8888 => 0,
            BufferFormat::Xrgb8888 => 1,
        };
        buf[37] = flags;
        buf[38..42].copy_from_slice(&n_tiles.to_be_bytes());
        stream.write_all(&buf).location(loc!())?;
        if !self.copy_rects.is_empty() {
            let count = self.copy_rects.len() as u8;
            stream.write_all(&[count]).location(loc!())?;
            for &cr in &self.copy_rects {
                cr.write_framed(stream).location(loc!())?;
            }
        }
        if let Some(cfg) = self.reset_tile_cache {
            let mut cfg_buf = [0u8; 8];
            cfg_buf[0..4].copy_from_slice(&cfg.l2_budget_bytes.to_be_bytes());
            cfg_buf[4..8].copy_from_slice(&cfg.max_slots.to_be_bytes());
            stream.write_all(&cfg_buf).location(loc!())?;
        }
        for &rect in &self.tile_rects {
            rect.write_framed(stream).location(loc!())?;
        }
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let mut buf = [0u8; RAW_BUFFER_HEADER_LEN];
        stream.read_exact(&mut buf).location(loc!())?;
        let frame_seq = u64::from_be_bytes(buf[0..8].try_into().unwrap());
        let client = ClientId(u64::from_be_bytes(buf[8..16].try_into().unwrap()));
        let surface = WlSurfaceId(u64::from_be_bytes(buf[16..24].try_into().unwrap()));
        let width = i32::from_be_bytes(buf[24..28].try_into().unwrap());
        let height = i32::from_be_bytes(buf[28..32].try_into().unwrap());
        let stride = i32::from_be_bytes(buf[32..36].try_into().unwrap());
        let format = match buf[36] {
            0 => BufferFormat::Argb8888,
            1 => BufferFormat::Xrgb8888,
            tag => bail!("invalid BufferFormat tag: {tag}"),
        };
        let flags = buf[37];
        if (flags & !HEADER_FLAGS_VALID) != 0 {
            bail!("invalid RawBufferHeader flags: {flags}");
        }
        let incremental = (flags & HEADER_FLAG_INCREMENTAL) != 0;
        let has_copy_rects = (flags & HEADER_FLAG_COPY_RECTS) != 0;
        let has_reset_tile_cache = (flags & HEADER_FLAG_RESET_TILE_CACHE) != 0;
        if has_copy_rects && !incremental {
            bail!("invalid RawBufferHeader flags: {flags} (CopyRects require incremental)");
        }
        let n_tiles = u32::from_be_bytes(buf[38..42].try_into().unwrap()) as usize;
        let metadata = BufferMetadata {
            width,
            height,
            stride,
            format,
        };
        metadata.validate().location(loc!())?;
        let width_u32 = width as u32;
        let height_u32 = height as u32;
        let max_tiles = (u64::from(width_u32) * u64::from(height_u32)).min(MAX_FRAME_TILES as u64);
        if n_tiles as u64 > max_tiles {
            bail!("tile count {n_tiles} exceeds maximum {max_tiles} for {width}x{height}");
        }
        let copy_rects = if has_copy_rects {
            let mut count_buf = [0u8; 1];
            stream.read_exact(&mut count_buf).location(loc!())?;
            let count = count_buf[0] as usize;
            if count == 0 || count > MAX_COPY_RECTS {
                bail!("invalid copy_rects count {count}: expected 1..={MAX_COPY_RECTS}");
            }
            let mut rects = Vec::with_capacity(count);
            for _ in 0..count {
                rects.push(CopyRect::read_framed(stream).location(loc!())?);
            }
            validate_copy_rects(&rects, width_u32, height_u32).location(loc!())?;
            rects
        } else {
            Vec::new()
        };
        let reset_tile_cache = if has_reset_tile_cache {
            let mut cfg_buf = [0u8; 8];
            stream.read_exact(&mut cfg_buf).location(loc!())?;
            let cfg = TileCacheConfig {
                l2_budget_bytes: u32::from_be_bytes(cfg_buf[0..4].try_into().unwrap()),
                max_slots: u32::from_be_bytes(cfg_buf[4..8].try_into().unwrap()),
            };
            cfg.validate().location(loc!())?;
            Some(cfg)
        } else {
            None
        };
        let mut tile_rects = Vec::with_capacity(n_tiles.min(1024));
        for _ in 0..n_tiles {
            let (rect, _) = TileRect::read_framed(stream).location(loc!())?;
            rect.validate_in_bounds(width_u32, height_u32)
                .location(loc!())?;
            tile_rects.push(rect);
        }
        Ok(Self {
            frame_seq,
            client,
            surface,
            metadata,
            incremental,
            copy_rects,
            reset_tile_cache,
            tile_rects,
        })
    }
}

#[inline]
fn shrink_vec_if_excess(v: &mut Vec<u8>) {
    if v.capacity() > v.len().saturating_add(4096) {
        v.shrink_to_fit();
    }
}

#[derive(Clone, Eq, PartialEq)]
pub enum EncodedBytes {
    Uncompressed(Vec<u8>),
    Zstd(Vec<u8>),
}

impl EncodedBytes {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Uncompressed(data) | Self::Zstd(data) => data.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn shrink_excess_capacity(&mut self) {
        match self {
            Self::Uncompressed(data) | Self::Zstd(data) => shrink_vec_if_excess(data),
        }
    }

    fn validate(&self, expected_uncompressed_len: usize) -> Result<()> {
        match self {
            Self::Uncompressed(data) => {
                if data.len() != expected_uncompressed_len {
                    bail!(
                        "uncompressed payload len {} != expected {expected_uncompressed_len}",
                        data.len()
                    );
                }
            },
            Self::Zstd(data) => {
                let max_len = zstd_safe::compress_bound(expected_uncompressed_len);
                if data.len() > max_len {
                    bail!(
                        "zstd payload len {} exceeds compress_bound {max_len}",
                        data.len()
                    );
                }
            },
        }
        Ok(())
    }

    fn write_framed<W: Write>(
        &self,
        expected_uncompressed_len: usize,
        stream: &mut W,
    ) -> Result<()> {
        match self {
            Self::Uncompressed(data) => {
                if data.len() != expected_uncompressed_len {
                    bail!(
                        "uncompressed payload len {} != expected {expected_uncompressed_len}",
                        data.len()
                    );
                }
                0u8.framed_write(stream).location(loc!())?;
                data.framed_write(stream).location(loc!())?;
            },
            Self::Zstd(data) => {
                1u8.framed_write(stream).location(loc!())?;
                data.framed_write(stream).location(loc!())?;
            },
        }
        Ok(())
    }

    fn read_framed<R: Read>(expected_uncompressed_len: usize, stream: &mut R) -> Result<Self> {
        match u8::framed_read(stream).location(loc!())? {
            0 => {
                let len = u32::framed_read(stream).location(loc!())? as usize;
                if len != expected_uncompressed_len {
                    bail!("uncompressed payload len {len} != expected {expected_uncompressed_len}");
                }
                Ok(Self::Uncompressed(
                    read_exact_vec(stream, len).location(loc!())?,
                ))
            },
            1 => {
                let max_len = zstd_safe::compress_bound(expected_uncompressed_len);
                Ok(Self::Zstd(
                    read_bounded_vec(stream, max_len).location(loc!())?,
                ))
            },
            tag => bail!("invalid EncodedBytes tag: {tag}"),
        }
    }
}

impl fmt::Debug for EncodedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uncompressed(v) => write!(f, "Uncompressed([{}])", v.len()),
            Self::Zstd(v) => write!(f, "Zstd([{}])", v.len()),
        }
    }
}

#[derive(Clone, Eq, PartialEq)]
pub enum AlphaChannel {
    Omitted,
    Constant(u8),
    Uncompressed(Vec<u8>),
    Zstd(Vec<u8>),
}

impl AlphaChannel {
    fn payload_len(&self) -> usize {
        match self {
            Self::Omitted => 0,
            Self::Constant(_) => 1,
            Self::Uncompressed(data) | Self::Zstd(data) => data.len(),
        }
    }

    fn shrink_excess_capacity(&mut self) {
        match self {
            Self::Omitted | Self::Constant(_) => {},
            Self::Uncompressed(data) | Self::Zstd(data) => shrink_vec_if_excess(data),
        }
    }

    fn validate(&self, expected_pixels: usize, has_alpha: bool) -> Result<()> {
        match self {
            Self::Omitted => Ok(()),
            Self::Constant(_) => {
                if !has_alpha {
                    bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
                }
                Ok(())
            },
            Self::Uncompressed(data) => {
                if !has_alpha {
                    bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
                }
                if data.len() != expected_pixels {
                    bail!(
                        "uncompressed alpha len {} != expected {expected_pixels}",
                        data.len()
                    );
                }
                Ok(())
            },
            Self::Zstd(data) => {
                if !has_alpha {
                    bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
                }
                let max_len = zstd_safe::compress_bound(expected_pixels);
                if data.len() > max_len {
                    bail!(
                        "zstd alpha len {} exceeds compress_bound {max_len}",
                        data.len()
                    );
                }
                Ok(())
            },
        }
    }

    fn write_framed<W: Write>(&self, expected_pixels: usize, stream: &mut W) -> Result<()> {
        match self {
            Self::Omitted => bail!("attempted to write omitted AlphaChannel"),
            Self::Constant(a) => {
                0u8.framed_write(stream).location(loc!())?;
                a.framed_write(stream).location(loc!())?;
            },
            Self::Uncompressed(data) => {
                if data.len() != expected_pixels {
                    bail!(
                        "uncompressed alpha len {} != expected {expected_pixels}",
                        data.len()
                    );
                }
                1u8.framed_write(stream).location(loc!())?;
                data.framed_write(stream).location(loc!())?;
            },
            Self::Zstd(data) => {
                2u8.framed_write(stream).location(loc!())?;
                data.framed_write(stream).location(loc!())?;
            },
        }
        Ok(())
    }

    fn read_framed<R: Read>(expected_pixels: usize, stream: &mut R) -> Result<Self> {
        match u8::framed_read(stream).location(loc!())? {
            0 => Ok(Self::Constant(u8::framed_read(stream).location(loc!())?)),
            1 => {
                let len = u32::framed_read(stream).location(loc!())? as usize;
                if len != expected_pixels {
                    bail!("uncompressed alpha len {len} != expected {expected_pixels}");
                }
                Ok(Self::Uncompressed(
                    read_exact_vec(stream, len).location(loc!())?,
                ))
            },
            2 => {
                let max_len = zstd_safe::compress_bound(expected_pixels);
                Ok(Self::Zstd(
                    read_bounded_vec(stream, max_len).location(loc!())?,
                ))
            },
            tag => bail!("invalid AlphaChannel tag: {tag}"),
        }
    }
}

impl fmt::Debug for AlphaChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Omitted => write!(f, "Omitted"),
            Self::Constant(a) => write!(f, "Constant({a})"),
            Self::Uncompressed(v) => write!(f, "Uncompressed([{}])", v.len()),
            Self::Zstd(v) => write!(f, "Zstd([{}])", v.len()),
        }
    }
}

/// Upper bound on valid JPEG payload size for a tile with `pixels` pixels,
/// enforced before allocating on wire reads (`<= 458,752 B` for a `256x256`
/// tile, exceeding `tj3JPEGBufSize` even for Q100 4:4:4 random noise).
#[inline]
pub(crate) fn max_jpeg_bytes(pixels: usize) -> usize {
    pixels * 6 + 65_536
}

/// Returns `true` iff `rect` exceeds `SUBTILE_W x SUBTILE_H` and may be
/// subdivided into `2..=4` sub-tiles.
#[inline]
pub(crate) fn is_splittable_rect(rect: TileRect) -> bool {
    rect.w > SUBTILE_W as u32 || rect.h > SUBTILE_H as u32
}

/// Validates that `sub_rect` is non-empty, strictly within `parent`, and
/// disjoint from every rect in `prior`.
fn validate_sub_rect_step(
    parent: TileRect,
    prior: &[SubTile],
    sub_rect: TileRect,
) -> Result<usize> {
    let sub_px = sub_rect.checked_pixels().location(loc!())?;
    let parent_x1 = parent
        .x
        .checked_add(parent.w)
        .context(loc!(), "parent TileRect x + w overflow")?;
    let parent_y1 = parent
        .y
        .checked_add(parent.h)
        .context(loc!(), "parent TileRect y + h overflow")?;
    let sx1 = sub_rect
        .x
        .checked_add(sub_rect.w)
        .context(loc!(), "SubTile x + w overflow")?;
    let sy1 = sub_rect
        .y
        .checked_add(sub_rect.h)
        .context(loc!(), "SubTile y + h overflow")?;
    if sub_rect.x < parent.x || sub_rect.y < parent.y || sx1 > parent_x1 || sy1 > parent_y1 {
        bail!("SubTile {sub_rect:?} lies outside parent TileRect {parent:?}");
    }
    if prior.iter().any(|prev| prev.rect.overlaps(sub_rect)) {
        bail!("SubTile {sub_rect:?} overlaps an earlier sub-tile in parent {parent:?}");
    }
    Ok(sub_px)
}

/// Validates that `sub_tiles` forms a strict non-overlapping partition of
/// splittable `parent` (`2..=4` sub-tiles covering exact area `parent.w * parent.h`).
pub(crate) fn validate_split_rects(parent: TileRect, sub_tiles: &[SubTile]) -> Result<()> {
    if !is_splittable_rect(parent) {
        bail!("Split payload on non-splittable tile {parent:?}");
    }
    if !(2..=4).contains(&sub_tiles.len()) {
        bail!(
            "invalid Split sub-tile count {}: expected 2..=4",
            sub_tiles.len()
        );
    }
    let parent_area = parent.checked_pixels().location(loc!())? as u64;
    let mut covered_area = 0u64;
    for (i, sub) in sub_tiles.iter().enumerate() {
        let sub_px = validate_sub_rect_step(parent, &sub_tiles[..i], sub.rect).location(loc!())?;
        covered_area += sub_px as u64;
    }
    if covered_area != parent_area {
        bail!("Split sub-tiles cover {covered_area} pixels, expected {parent_area} for {parent:?}");
    }
    Ok(())
}

#[derive(Clone, Eq, PartialEq)]
pub enum LeafPayload {
    Solid([u8; 4]),
    Palette {
        has_alpha: bool,
        palette: Vec<u8>,
        data: EncodedBytes,
    },
    AosZstd {
        predictors: Vec<u8>,
        color: EncodedBytes,
        alpha: AlphaChannel,
    },
    Jpeg {
        data: Vec<u8>,
        alpha: AlphaChannel,
    },
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SubTile {
    pub rect: TileRect,
    pub payload: LeafPayload,
}

#[derive(Clone, Eq, PartialEq)]
pub enum TilePayload {
    Leaf(LeafPayload),
    Split(Vec<SubTile>),
    CacheHit(CacheHitRef),
}

const PAYLOAD_TAG_SOLID_OPAQUE: u8 = 0;
const PAYLOAD_TAG_SOLID_ALPHA: u8 = 1;
const PAYLOAD_TAG_PALETTE_OPAQUE: u8 = 2;
const PAYLOAD_TAG_PALETTE_ALPHA: u8 = 3;
const PAYLOAD_TAG_AOS_OPAQUE: u8 = 4;
const PAYLOAD_TAG_AOS_ALPHA: u8 = 5;
const PAYLOAD_TAG_JPEG_OPAQUE: u8 = 6;
const PAYLOAD_TAG_JPEG_ALPHA: u8 = 7;
const PAYLOAD_TAG_SPLIT: u8 = 8;
const PAYLOAD_TAG_CACHE_HIT: u8 = 9;
const PAYLOAD_FLAG_CACHE_PUT: u8 = 0x80;
const PAYLOAD_FLAG_CACHE_PUT_MAIN: u8 = 0x40;
const PAYLOAD_FLAGS_CACHE_PUT: u8 = PAYLOAD_FLAG_CACHE_PUT | PAYLOAD_FLAG_CACHE_PUT_MAIN;

impl LeafPayload {
    fn payload_len(&self) -> usize {
        match self {
            Self::Solid(px) => {
                if px[3] == 0xFF {
                    3
                } else {
                    4
                }
            },
            Self::Palette { palette, data, .. } => 1 + palette.len() + data.len(),
            Self::AosZstd {
                predictors,
                color,
                alpha,
            } => predictors.len() + color.len() + alpha.payload_len(),
            Self::Jpeg { data, alpha } => data.len() + alpha.payload_len(),
        }
    }

    fn shrink_excess_capacity(&mut self) {
        match self {
            Self::Solid(_) => {},
            Self::Palette { palette, data, .. } => {
                shrink_vec_if_excess(palette);
                data.shrink_excess_capacity();
            },
            Self::AosZstd {
                predictors,
                color,
                alpha,
            } => {
                shrink_vec_if_excess(predictors);
                color.shrink_excess_capacity();
                alpha.shrink_excess_capacity();
            },
            Self::Jpeg { data, alpha } => {
                shrink_vec_if_excess(data);
                alpha.shrink_excess_capacity();
            },
        }
    }

    fn validate(&self, rect: TileRect, pixels: usize, has_alpha: bool) -> Result<()> {
        match self {
            Self::Solid(px) => {
                if px[3] != 0xFF && !has_alpha {
                    bail!("translucent Solid tile on Xrgb8888 buffer");
                }
                Ok(())
            },
            Self::Palette {
                has_alpha: pal_alpha,
                palette,
                data,
            } => {
                if *pal_alpha && !has_alpha {
                    bail!("translucent Palette tile on Xrgb8888 buffer");
                }
                let entry_bytes = if *pal_alpha { 4 } else { 3 };
                if !palette.len().is_multiple_of(entry_bytes) {
                    bail!(
                        "palette byte len {} is not a multiple of {entry_bytes}",
                        palette.len()
                    );
                }
                let n_colors = palette.len() / entry_bytes;
                if !(2..=256).contains(&n_colors) {
                    bail!("invalid palette color count {n_colors}");
                }
                let expected_len = packed_palette_indices_len(pixels, n_colors);
                data.validate(expected_len).location(loc!())
            },
            Self::AosZstd {
                predictors,
                color,
                alpha,
            } => {
                let expected_pred_len = (rect.h as usize).div_ceil(4);
                if predictors.len() != expected_pred_len {
                    bail!(
                        "predictors len {} != expected {expected_pred_len}",
                        predictors.len()
                    );
                }
                color.validate(pixels * 3).location(loc!())?;
                alpha.validate(pixels, has_alpha).location(loc!())
            },
            Self::Jpeg { data, alpha } => {
                let max_bytes = max_jpeg_bytes(pixels);
                if data.is_empty() || data.len() > max_bytes {
                    bail!(
                        "invalid JPEG payload len {} (expected 1..={max_bytes})",
                        data.len()
                    );
                }
                alpha.validate(pixels, has_alpha).location(loc!())
            },
        }
    }

    fn write_framed_with_put<W: Write>(
        &self,
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        cache_put: Option<CachePut>,
        stream: &mut W,
    ) -> Result<()> {
        let put_flags = match cache_put {
            Some(put) if put.admit_main => PAYLOAD_FLAGS_CACHE_PUT,
            Some(_) => PAYLOAD_FLAG_CACHE_PUT,
            None => 0,
        };
        let write_tag = |tag: u8, stream: &mut W| -> Result<()> {
            (tag | put_flags).framed_write(stream).location(loc!())?;
            if let Some(put) = cache_put {
                write_u24(put.slot_id, stream).location(loc!())?;
            }
            Ok(())
        };
        match self {
            Self::Solid(px) => {
                if px[3] == 0xFF {
                    write_tag(PAYLOAD_TAG_SOLID_OPAQUE, stream)?;
                    stream.write_all(&px[0..3]).location(loc!())?;
                } else {
                    if !has_alpha {
                        bail!("translucent Solid tile on Xrgb8888 buffer");
                    }
                    write_tag(PAYLOAD_TAG_SOLID_ALPHA, stream)?;
                    stream.write_all(px).location(loc!())?;
                }
            },
            Self::Palette {
                has_alpha: pal_alpha,
                palette,
                data,
            } => {
                if *pal_alpha && !has_alpha {
                    bail!("translucent Palette tile on Xrgb8888 buffer");
                }
                let entry_bytes = if *pal_alpha { 4 } else { 3 };
                if !palette.len().is_multiple_of(entry_bytes) {
                    bail!(
                        "palette byte len {} is not a multiple of {entry_bytes}",
                        palette.len()
                    );
                }
                let n_colors = palette.len() / entry_bytes;
                if !(2..=256).contains(&n_colors) {
                    bail!("invalid palette color count {n_colors}");
                }
                let tag = if *pal_alpha {
                    PAYLOAD_TAG_PALETTE_ALPHA
                } else {
                    PAYLOAD_TAG_PALETTE_OPAQUE
                };
                write_tag(tag, stream)?;
                ((n_colors - 2) as u8)
                    .framed_write(stream)
                    .location(loc!())?;
                stream.write_all(palette).location(loc!())?;
                let expected_len = packed_palette_indices_len(pixels, n_colors);
                data.write_framed(expected_len, stream).location(loc!())?;
            },
            Self::AosZstd {
                predictors,
                color,
                alpha,
            } => {
                let expected_pred_len = (rect.h as usize).div_ceil(4);
                if predictors.len() != expected_pred_len {
                    bail!(
                        "predictors len {} != expected {expected_pred_len}",
                        predictors.len()
                    );
                }
                let color_bytes = pixels * 3;
                if matches!(alpha, AlphaChannel::Omitted) {
                    write_tag(PAYLOAD_TAG_AOS_OPAQUE, stream)?;
                    stream.write_all(predictors).location(loc!())?;
                    color.write_framed(color_bytes, stream).location(loc!())?;
                } else {
                    if !has_alpha {
                        bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
                    }
                    write_tag(PAYLOAD_TAG_AOS_ALPHA, stream)?;
                    stream.write_all(predictors).location(loc!())?;
                    color.write_framed(color_bytes, stream).location(loc!())?;
                    alpha.write_framed(pixels, stream).location(loc!())?;
                }
            },
            Self::Jpeg { data, alpha } => {
                let max_bytes = max_jpeg_bytes(pixels);
                if data.is_empty() || data.len() > max_bytes {
                    bail!(
                        "invalid JPEG payload len {} (expected 1..={max_bytes})",
                        data.len()
                    );
                }
                if matches!(alpha, AlphaChannel::Omitted) {
                    write_tag(PAYLOAD_TAG_JPEG_OPAQUE, stream)?;
                    data.framed_write(stream).location(loc!())?;
                } else {
                    if !has_alpha {
                        bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
                    }
                    write_tag(PAYLOAD_TAG_JPEG_ALPHA, stream)?;
                    data.framed_write(stream).location(loc!())?;
                    alpha.write_framed(pixels, stream).location(loc!())?;
                }
            },
        }
        Ok(())
    }

    fn write_framed<W: Write>(
        &self,
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        stream: &mut W,
    ) -> Result<()> {
        self.write_framed_with_put(rect, pixels, has_alpha, None, stream)
    }

    fn read_framed_with_tag<R: Read>(
        tag: u8,
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        match tag {
            PAYLOAD_TAG_SOLID_OPAQUE => {
                let mut bgr = [0u8; 3];
                stream.read_exact(&mut bgr).location(loc!())?;
                Ok(Self::Solid([bgr[0], bgr[1], bgr[2], 0xFF]))
            },
            PAYLOAD_TAG_SOLID_ALPHA => {
                if !has_alpha {
                    bail!("unexpected translucent Solid tile on Xrgb8888 buffer");
                }
                let mut bgra = [0u8; 4];
                stream.read_exact(&mut bgra).location(loc!())?;
                Ok(Self::Solid(bgra))
            },
            PAYLOAD_TAG_PALETTE_OPAQUE | PAYLOAD_TAG_PALETTE_ALPHA => {
                let pal_alpha = tag == PAYLOAD_TAG_PALETTE_ALPHA;
                if pal_alpha && !has_alpha {
                    bail!("unexpected translucent Palette tile on Xrgb8888 buffer");
                }
                let n_colors_minus_2 = u8::framed_read(stream).location(loc!())?;
                if n_colors_minus_2 > 254 {
                    bail!("invalid palette count tag: {n_colors_minus_2}");
                }
                let n_colors = usize::from(n_colors_minus_2) + 2;
                let entry_bytes = if pal_alpha { 4 } else { 3 };
                let palette = read_exact_vec(stream, n_colors * entry_bytes).location(loc!())?;
                let expected_len = packed_palette_indices_len(pixels, n_colors);
                let data = EncodedBytes::read_framed(expected_len, stream).location(loc!())?;
                Ok(Self::Palette {
                    has_alpha: pal_alpha,
                    palette,
                    data,
                })
            },
            PAYLOAD_TAG_AOS_OPAQUE | PAYLOAD_TAG_AOS_ALPHA => {
                let with_alpha = tag == PAYLOAD_TAG_AOS_ALPHA;
                if with_alpha && !has_alpha {
                    bail!("unexpected alpha payload on Xrgb8888 buffer");
                }
                let pred_len = (rect.h as usize).div_ceil(4);
                let predictors = read_exact_vec(stream, pred_len).location(loc!())?;
                let color = EncodedBytes::read_framed(pixels * 3, stream).location(loc!())?;
                let alpha = if with_alpha {
                    AlphaChannel::read_framed(pixels, stream).location(loc!())?
                } else {
                    AlphaChannel::Omitted
                };
                Ok(Self::AosZstd {
                    predictors,
                    color,
                    alpha,
                })
            },
            PAYLOAD_TAG_JPEG_OPAQUE | PAYLOAD_TAG_JPEG_ALPHA => {
                let with_alpha = tag == PAYLOAD_TAG_JPEG_ALPHA;
                if with_alpha && !has_alpha {
                    bail!("unexpected alpha payload on Xrgb8888 buffer");
                }
                let data = read_bounded_vec(stream, max_jpeg_bytes(pixels)).location(loc!())?;
                if data.is_empty() {
                    bail!("empty JPEG payload");
                }
                let alpha = if with_alpha {
                    AlphaChannel::read_framed(pixels, stream).location(loc!())?
                } else {
                    AlphaChannel::Omitted
                };
                Ok(Self::Jpeg { data, alpha })
            },
            _ => bail!("invalid LeafPayload tag: {tag}"),
        }
    }

    fn read_framed<R: Read>(
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        let tag = u8::framed_read(stream).location(loc!())?;
        Self::read_framed_with_tag(tag, rect, pixels, has_alpha, stream)
    }
}

impl fmt::Debug for LeafPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Solid(px) => write!(f, "Solid({px:?})"),
            Self::Palette {
                has_alpha,
                palette,
                data,
            } => f
                .debug_struct("Palette")
                .field("has_alpha", has_alpha)
                .field("palette_bytes", &palette.len())
                .field("data", data)
                .finish(),
            Self::AosZstd {
                predictors,
                color,
                alpha,
            } => f
                .debug_struct("AosZstd")
                .field("predictors_bytes", &predictors.len())
                .field("color", color)
                .field("alpha", alpha)
                .finish(),
            Self::Jpeg { data, alpha } => f
                .debug_struct("Jpeg")
                .field("bytes", &data.len())
                .field("alpha", alpha)
                .finish(),
        }
    }
}

impl TilePayload {
    pub(crate) fn payload_len(&self) -> usize {
        match self {
            Self::Leaf(leaf) => leaf.payload_len(),
            Self::Split(subs) => {
                1 + subs
                    .iter()
                    .map(|s| TILE_RECT_LEN + 1 + s.payload.payload_len())
                    .sum::<usize>()
            },
            Self::CacheHit(_) => 3,
        }
    }

    /// Deterministic compressed L2 byte charge shared identically by `wprsd`
    /// and `wprsc` for lockstep S3-FIFO accounting.
    #[inline]
    pub fn l2_cached_bytes(&self) -> usize {
        self.payload_len().saturating_add(L2_SLOT_OVERHEAD_BYTES)
    }

    pub(crate) fn shrink_excess_capacity(&mut self) {
        match self {
            Self::Leaf(leaf) => leaf.shrink_excess_capacity(),
            Self::Split(subs) => {
                for sub in subs {
                    sub.payload.shrink_excess_capacity();
                }
            },
            Self::CacheHit(_) => {},
        }
    }

    /// Shifts `Split` sub-tile rects so the parent tile origin is `(0, 0)`,
    /// allowing an L2-cached `Split` payload to be decoded at any target `(x, y)`.
    pub(crate) fn normalize_origin(&mut self, origin_x: u32, origin_y: u32) {
        if let Self::Split(subs) = self {
            for sub in subs {
                debug_assert!(sub.rect.x >= origin_x && sub.rect.y >= origin_y);
                sub.rect.x -= origin_x;
                sub.rect.y -= origin_y;
            }
        }
    }

    /// Validates a non-`CacheHit` payload structurally in O(1) without
    /// decompressing, used when skipping pixel decode in `puts_only` mode.
    pub(crate) fn validate_put(&self, rect: TileRect, has_alpha: bool) -> Result<()> {
        match self {
            Self::Leaf(leaf) => {
                let pixels = rect.checked_pixels().location(loc!())?;
                leaf.validate(rect, pixels, has_alpha).location(loc!())
            },
            Self::Split(sub_tiles) => {
                validate_split_rects(rect, sub_tiles).location(loc!())?;
                for sub in sub_tiles {
                    let sub_px = sub.rect.checked_pixels().location(loc!())?;
                    sub.payload
                        .validate(sub.rect, sub_px, has_alpha)
                        .location(loc!())?;
                }
                Ok(())
            },
            Self::CacheHit(_) => bail!("CacheHit payload cannot also carry cache_put"),
        }
    }

    fn write_framed<W: Write>(
        &self,
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        cache_put: Option<CachePut>,
        stream: &mut W,
    ) -> Result<()> {
        if let Some(put) = cache_put
            && put.slot_id as usize >= MAX_WIRE_TILE_CACHE_SLOTS
        {
            bail!(
                "tile cache_put slot_id {} out of range (max {MAX_WIRE_TILE_CACHE_SLOTS})",
                put.slot_id
            );
        }
        match self {
            Self::Leaf(leaf) => {
                leaf.write_framed_with_put(rect, pixels, has_alpha, cache_put, stream)
            },
            Self::Split(sub_tiles) => {
                validate_split_rects(rect, sub_tiles).location(loc!())?;
                let put_flags = match cache_put {
                    Some(put) if put.admit_main => PAYLOAD_FLAGS_CACHE_PUT,
                    Some(_) => PAYLOAD_FLAG_CACHE_PUT,
                    None => 0,
                };
                (PAYLOAD_TAG_SPLIT | put_flags)
                    .framed_write(stream)
                    .location(loc!())?;
                if let Some(put) = cache_put {
                    write_u24(put.slot_id, stream).location(loc!())?;
                }
                (sub_tiles.len() as u8)
                    .framed_write(stream)
                    .location(loc!())?;
                for sub in sub_tiles {
                    let sub_px = sub.rect.checked_pixels().location(loc!())?;
                    sub.rect.write_framed(stream).location(loc!())?;
                    sub.payload
                        .write_framed(sub.rect, sub_px, has_alpha, stream)
                        .location(loc!())?;
                }
                Ok(())
            },
            Self::CacheHit(hit_ref) => {
                if cache_put.is_some() {
                    bail!("CacheHit payload cannot also carry cache_put");
                }
                hit_ref.validate_for_rect(rect).location(loc!())?;
                let packed = hit_ref.to_u24().location(loc!())?;
                PAYLOAD_TAG_CACHE_HIT
                    .framed_write(stream)
                    .location(loc!())?;
                write_u24(packed, stream).location(loc!())?;
                Ok(())
            },
        }
    }

    fn read_framed<R: Read>(
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<(Option<CachePut>, Self)> {
        let raw_tag = u8::framed_read(stream).location(loc!())?;
        let is_put = (raw_tag & PAYLOAD_FLAG_CACHE_PUT) != 0;
        let admit_main = (raw_tag & PAYLOAD_FLAG_CACHE_PUT_MAIN) != 0;
        if admit_main && !is_put {
            bail!("invalid TilePayload tag {raw_tag:#04x}: CACHE_PUT_MAIN without CACHE_PUT");
        }
        let tag = raw_tag & !PAYLOAD_FLAGS_CACHE_PUT;
        if tag == PAYLOAD_TAG_CACHE_HIT {
            if is_put {
                bail!("CacheHit payload cannot also carry CachePut flag");
            }
            let packed = read_u24(stream).location(loc!())?;
            let hit_ref = CacheHitRef::from_u24(packed).location(loc!())?;
            hit_ref.validate_for_rect(rect).location(loc!())?;
            return Ok((None, Self::CacheHit(hit_ref)));
        }
        if tag > PAYLOAD_TAG_SPLIT {
            bail!("invalid TilePayload tag: {raw_tag}");
        }
        let cache_put = if is_put {
            let slot_id = read_u24(stream).location(loc!())?;
            if slot_id as usize >= MAX_WIRE_TILE_CACHE_SLOTS {
                bail!(
                    "tile cache_put slot_id {slot_id} out of range (max {MAX_WIRE_TILE_CACHE_SLOTS})"
                );
            }
            Some(CachePut {
                slot_id,
                admit_main,
            })
        } else {
            None
        };
        if tag == PAYLOAD_TAG_SPLIT {
            if !is_splittable_rect(rect) {
                bail!("unexpected Split payload on non-splittable tile {rect:?}");
            }
            let n_sub = usize::from(u8::framed_read(stream).location(loc!())?);
            if !(2..=4).contains(&n_sub) {
                bail!("invalid Split sub-tile count {n_sub}: expected 2..=4");
            }
            let mut sub_tiles = Vec::with_capacity(n_sub);
            let mut covered_area = 0u64;
            for _ in 0..n_sub {
                let (sub_rect, sub_px) = TileRect::read_framed(stream).location(loc!())?;
                validate_sub_rect_step(rect, &sub_tiles, sub_rect).location(loc!())?;
                let payload = LeafPayload::read_framed(sub_rect, sub_px, has_alpha, stream)
                    .location(loc!())?;
                covered_area += sub_px as u64;
                sub_tiles.push(SubTile {
                    rect: sub_rect,
                    payload,
                });
            }
            if covered_area != pixels as u64 {
                bail!(
                    "Split sub-tiles cover {covered_area} pixels, expected {pixels} for {rect:?}"
                );
            }
            Ok((cache_put, Self::Split(sub_tiles)))
        } else {
            Ok((
                cache_put,
                Self::Leaf(
                    LeafPayload::read_framed_with_tag(tag, rect, pixels, has_alpha, stream)
                        .location(loc!())?,
                ),
            ))
        }
    }
}

impl fmt::Debug for TilePayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Leaf(leaf) => fmt::Debug::fmt(leaf, f),
            Self::Split(subs) => f.debug_tuple("Split").field(subs).finish(),
            Self::CacheHit(hit_ref) => f.debug_tuple("CacheHit").field(hit_ref).finish(),
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CompressedTile {
    pub tile_idx: u32,
    pub cache_put: Option<CachePut>,
    pub payload: TilePayload,
}

impl CompressedTile {
    pub fn compressed_len(&self) -> usize {
        usize::from(self.cache_put.is_some()) * 3 + self.payload.payload_len()
    }

    fn write_framed<W: Write>(
        &self,
        rect: TileRect,
        has_alpha: bool,
        stream: &mut W,
    ) -> Result<()> {
        let pixels = rect.checked_pixels().location(loc!())?;
        self.tile_idx.framed_write(stream).location(loc!())?;
        self.payload
            .write_framed(rect, pixels, has_alpha, self.cache_put, stream)
            .location(loc!())
    }

    fn read_framed<R: Read>(
        tile_rects: &[TileRect],
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        let tile_idx = u32::framed_read(stream).location(loc!())?;
        let rect = *tile_rects.get(tile_idx as usize).with_context(loc!(), || {
            format!(
                "tile_idx {tile_idx} out of bounds for {} tiles",
                tile_rects.len()
            )
        })?;
        let pixels = rect.checked_pixels().location(loc!())?;
        let (cache_put, payload) =
            TilePayload::read_framed(rect, pixels, has_alpha, stream).location(loc!())?;
        Ok(Self {
            tile_idx,
            cache_put,
            payload,
        })
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CompressedTiles {
    pub metadata: BufferMetadata,
    pub tile_rects: Vec<TileRect>,
    pub tiles: Vec<CompressedTile>,
}

impl CompressedTiles {
    pub fn size(&self) -> usize {
        self.tiles.iter().map(CompressedTile::compressed_len).sum()
    }
}

const MAX_COALESCED_TILE_BYTES: usize = 256 * 1024;

/// Per-tile stream marker indicating the next item is a framed `CompressedTile`.
pub const TILE_STREAM_TILE: u8 = 0;

/// Per-tile stream marker indicating an interleaved high-priority compressed
/// `Object` payload precedes the next tile in the `RawBuffer` stream.
pub const TILE_STREAM_INTERLEAVED_OBJECT: u8 = 1;

fn write_stream_tile<W: Write>(
    tile: &CompressedTile,
    tile_rects: &[TileRect],
    has_alpha: bool,
    stream: &mut W,
) -> Result<usize> {
    let rect = *tile_rects
        .get(tile.tile_idx as usize)
        .with_context(loc!(), || {
            format!(
                "tile_idx {} out of bounds for {} tiles",
                tile.tile_idx,
                tile_rects.len()
            )
        })?;
    TILE_STREAM_TILE.framed_write(stream).location(loc!())?;
    tile.write_framed(rect, has_alpha, stream)
        .location(loc!())?;
    Ok(tile.compressed_len())
}

fn recv_tile_or_interleave<W, F>(
    tiles: &Receiver<CompressedTile>,
    stream: &mut W,
    high_notify: &mut Option<&Receiver<()>>,
    drain_high: &mut F,
) -> Result<CompressedTile>
where
    W: Write,
    F: FnMut(&mut W) -> Result<bool>,
{
    loop {
        let Some(notify_rx) = *high_notify else {
            return tiles
                .recv()
                .context(loc!(), "tile sender dropped before sending all tiles");
        };
        // Clear any stale notification token, then re-check `drain_high`
        // before blocking in `select!` so a concurrent high-priority send
        // cannot be missed.
        match notify_rx.try_recv() {
            Ok(()) | Err(crossbeam_channel::TryRecvError::Empty) => {},
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                *high_notify = None;
                if drain_high(stream).location(loc!())? {
                    stream.flush().location(loc!())?;
                }
                continue;
            },
        }
        if drain_high(stream).location(loc!())? {
            stream.flush().location(loc!())?;
        }
        crossbeam_channel::select! {
            recv(tiles) -> tile_res => {
                return tile_res
                    .context(loc!(), "tile sender dropped before sending all tiles");
            },
            recv(notify_rx) -> notify_res => {
                if notify_res.is_err() {
                    *high_notify = None;
                }
                if drain_high(stream).location(loc!())? {
                    stream.flush().location(loc!())?;
                }
            },
        }
    }
}

pub struct StreamingCompressedTiles {
    pub header: RawBufferHeader,
    pub tiles: Receiver<CompressedTile>,
}

impl StreamingCompressedTiles {
    pub fn uncompressed_size(&self) -> usize {
        let n_channels = match self.header.metadata.format {
            BufferFormat::Argb8888 => 4,
            BufferFormat::Xrgb8888 => 3,
        };
        let total_pixels: usize = self
            .header
            .tile_rects
            .iter()
            .map(|r| r.w as usize * r.h as usize)
            .sum();
        total_pixels * n_channels
    }

    pub fn framed_write<W: Write>(self, stream: &mut W) -> Result<usize> {
        self.framed_write_with_interleave(stream, None, |_| Ok(false))
    }

    /// Streams `RawBufferHeader` followed by marker-framed tiles, invoking
    /// `drain_high` at every tile boundary (and while waiting for tiles when
    /// `high_notify` is provided) so high-priority objects can interleave
    /// immediately with a `TILE_STREAM_INTERLEAVED_OBJECT` marker.
    ///
    /// `drain_high` returns `Ok(true)` if it wrote one or more interleaved
    /// objects that should be flushed to `stream` immediately.
    pub fn framed_write_with_interleave<W, F>(
        self,
        stream: &mut W,
        mut high_notify: Option<&Receiver<()>>,
        mut drain_high: F,
    ) -> Result<usize>
    where
        W: Write,
        F: FnMut(&mut W) -> Result<bool>,
    {
        let has_alpha = self.header.metadata.format == BufferFormat::Argb8888;
        self.header.framed_write(stream).location(loc!())?;
        // Flush the header immediately so `wprsc` can prepare the destination
        // `wl_shm` canvas (including any 2-slot swapchain rect copies) while
        // the first tile is still compressing.
        stream.flush().location(loc!())?;

        let tile_rects = &self.header.tile_rects;
        let mut remaining = tile_rects.len();
        let mut total_compressed_size = 0;

        while remaining > 0 {
            if drain_high(stream).location(loc!())? {
                stream.flush().location(loc!())?;
            }

            let tile = match self.tiles.try_recv() {
                Ok(tile) => tile,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    bail!("tile sender dropped before sending all tiles");
                },
                Err(crossbeam_channel::TryRecvError::Empty) => {
                    let tile = recv_tile_or_interleave(
                        &self.tiles,
                        stream,
                        &mut high_notify,
                        &mut drain_high,
                    )
                    .location(loc!())?;
                    if drain_high(stream).location(loc!())? {
                        stream.flush().location(loc!())?;
                    }
                    tile
                },
            };

            let mut batch_bytes =
                write_stream_tile(&tile, tile_rects, has_alpha, stream).location(loc!())?;
            total_compressed_size += batch_bytes;
            remaining -= 1;

            while remaining > 0 && batch_bytes < MAX_COALESCED_TILE_BYTES {
                if drain_high(stream).location(loc!())? {
                    stream.flush().location(loc!())?;
                    batch_bytes = 0;
                }
                let Ok(tile) = self.tiles.try_recv() else {
                    break;
                };
                let tile_len =
                    write_stream_tile(&tile, tile_rects, has_alpha, stream).location(loc!())?;
                batch_bytes += tile_len;
                total_compressed_size += tile_len;
                remaining -= 1;
            }

            stream.flush().location(loc!())?;
        }

        Ok(total_compressed_size)
    }
}

pub struct CompressedTileStream {
    pub header: RawBufferHeader,
    pub tiles: Receiver<Result<CompressedTile>>,
}

impl CompressedTileStream {
    pub fn read_from_stream<R: Read, F>(stream: &mut R, on_stream: F) -> Result<()>
    where
        F: FnOnce(Self) -> Result<()>,
    {
        Self::read_from_stream_with_interleave(stream, on_stream, |_| {
            bail!("unexpected interleaved object in raw CompressedTileStream")
        })
    }

    pub fn read_from_stream_with_interleave<R: Read, F, G>(
        stream: &mut R,
        on_stream: F,
        mut on_interleaved_object: G,
    ) -> Result<()>
    where
        F: FnOnce(Self) -> Result<()>,
        G: FnMut(&mut R) -> Result<()>,
    {
        let header = RawBufferHeader::framed_read(stream).location(loc!())?;
        let has_alpha = header.metadata.format == BufferFormat::Argb8888;
        let tile_rects = header.tile_rects.clone();
        let n_tiles = tile_rects.len();
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        on_stream(Self {
            header,
            tiles: tiles_rx,
        })
        .location(loc!())?;

        for _ in 0..n_tiles {
            let tile = loop {
                let marker = match u8::framed_read(stream) {
                    Ok(marker) => marker,
                    Err(err) => {
                        _ = tiles_tx.send(Err(anyhow!("{err:#}")));
                        return Err(err).location(loc!());
                    },
                };
                match marker {
                    TILE_STREAM_TILE => {
                        match CompressedTile::read_framed(&tile_rects, has_alpha, stream) {
                            Ok(tile) => break tile,
                            Err(err) => {
                                _ = tiles_tx.send(Err(anyhow!("{err:#}")));
                                return Err(err).location(loc!());
                            },
                        }
                    },
                    TILE_STREAM_INTERLEAVED_OBJECT => {
                        if let Err(err) = on_interleaved_object(stream) {
                            _ = tiles_tx.send(Err(anyhow!("{err:#}")));
                            return Err(err).location(loc!());
                        }
                    },
                    other => {
                        let err = anyhow!("invalid tile stream marker: {other}");
                        _ = tiles_tx.send(Err(anyhow!("{err:#}")));
                        return Err(err).location(loc!());
                    },
                }
            };
            // Drain all `n_tiles` off `stream` even if the consumer dropped
            // `tiles_rx` early (e.g. when `handle_buffer` fails to decode) so
            // unread tile bytes cannot desynchronize the next `MessageType` on
            // the socket.
            _ = tiles_tx.send(Ok(tile));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_usize_framed_write_u32_overflow() {
        assert!(
            ((u32::MAX as usize) + 1)
                .framed_write(&mut Vec::new())
                .is_err()
        );
    }

    #[test]
    fn test_vec_u8_framed_read_short_read_and_roundtrip() {
        assert!(Vec::<u8>::framed_read(&mut [0u8, 0, 0, 4, 1, 2].as_slice()).is_err());
        assert!(Vec::<u8>::framed_read(&mut [0xFFu8; 4].as_slice()).is_err());
        assert_eq!(
            Vec::<u8>::framed_read(&mut [0u8, 0, 0, 2, 1, 2].as_slice()).unwrap(),
            vec![1, 2]
        );
    }

    #[test]
    fn test_tile_rect_bounds_and_overlap() {
        let r = TileRect {
            x: 10,
            y: 20,
            w: 256,
            h: 256,
        };
        assert_eq!(r.checked_pixels().unwrap(), TILE_PIXELS);
        assert_eq!(r.validate_in_bounds(266, 276).unwrap(), TILE_PIXELS);
        assert!(r.validate_in_bounds(265, 276).is_err());
        assert!(r.validate_in_bounds(266, 275).is_err());

        // Empty, oversized (> TILE_PIXELS), and u32::MAX overflow rects.
        for bad in [
            TileRect {
                x: 0,
                y: 0,
                w: 0,
                h: 10,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 10,
                h: 0,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 257,
                h: 256,
            },
            TileRect {
                x: u32::MAX,
                y: 0,
                w: 1,
                h: 1,
            },
            TileRect {
                x: 0,
                y: u32::MAX,
                w: 1,
                h: 1,
            },
        ] {
            assert!(bad.validate_in_bounds(1000, 1000).is_err());
        }

        // Adjacent tiles do not overlap; overlapping tiles do.
        let a = TileRect {
            x: 0,
            y: 0,
            w: 10,
            h: 10,
        };
        assert!(!a.overlaps(TileRect {
            x: 10,
            y: 0,
            w: 10,
            h: 10,
        }));
        assert!(!a.overlaps(TileRect {
            x: 0,
            y: 10,
            w: 10,
            h: 10,
        }));
        assert!(a.overlaps(TileRect {
            x: 9,
            y: 9,
            w: 10,
            h: 10,
        }));
        assert!(a.overlaps(a));
    }

    #[test]
    fn test_raw_buffer_header_and_tile_payload_framing() {
        for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
            for (incremental, tile_rects) in [
                (
                    false,
                    vec![
                        TileRect {
                            x: 0,
                            y: 0,
                            w: 256,
                            h: 256,
                        },
                        TileRect {
                            x: 256,
                            y: 0,
                            w: 256,
                            h: 256,
                        },
                    ],
                ),
                (true, vec![]),
                (
                    true,
                    vec![
                        TileRect {
                            x: 128,
                            y: 0,
                            w: 128,
                            h: 128,
                        },
                        TileRect {
                            x: 512,
                            y: 256,
                            w: 128,
                            h: 224,
                        },
                    ],
                ),
            ] {
                let hdr = RawBufferHeader {
                    frame_seq: 123_456_789,
                    client: ClientId(42),
                    surface: WlSurfaceId(99),
                    metadata: BufferMetadata {
                        width: 640,
                        height: 480,
                        stride: 640 * 4 + 16,
                        format,
                    },
                    incremental,
                    copy_rects: Vec::new(),
                    reset_tile_cache: None,
                    tile_rects,
                };
                let mut wire = Vec::new();
                hdr.framed_write(&mut wire).unwrap();
                let decoded = RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap();
                assert_eq!(decoded, hdr);
                assert_eq!(decoded.metadata.validate().unwrap(), 480 * (640 + 4));
            }
        }

        // Valid fixed prefix helper for negative header tests (`640x480` Xrgb).
        let make_header_prefix = |w: i32, h: i32, stride: i32, fmt: u8, inc: u8, n_tiles: u32| {
            let mut buf = [0u8; RAW_BUFFER_HEADER_LEN];
            buf[24..28].copy_from_slice(&w.to_be_bytes());
            buf[28..32].copy_from_slice(&h.to_be_bytes());
            buf[32..36].copy_from_slice(&stride.to_be_bytes());
            buf[36] = fmt;
            buf[37] = inc;
            buf[38..42].copy_from_slice(&n_tiles.to_be_bytes());
            buf
        };

        // Invalid BufferFormat, incremental tag, invalid metadata, and excessive
        // tile count (`> width * height` or `> MAX_FRAME_TILES`) must fail
        // before reading/allocating tile rects.
        assert!(
            RawBufferHeader::framed_read(
                &mut make_header_prefix(640, 480, 640 * 4, 9, 0, 0).as_slice()
            )
            .is_err()
        );
        assert!(
            RawBufferHeader::framed_read(
                &mut make_header_prefix(640, 480, 640 * 4, 1, 2, 0).as_slice()
            )
            .is_err()
        );
        assert!(
            RawBufferHeader::framed_read(
                &mut make_header_prefix(0, 480, 640 * 4, 1, 0, 0).as_slice()
            )
            .is_err()
        );
        // Excessive tile count (`> width * height` or `> MAX_FRAME_TILES`) must
        // fail BEFORE reading or allocating any `TileRect`s.
        let unit_rect = TileRect {
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        };
        let mut too_many_for_2x2 = make_header_prefix(2, 2, 8, 1, 1, 5).to_vec();
        for _ in 0..5 {
            unit_rect.write_framed(&mut too_many_for_2x2).unwrap();
        }
        let mut rdr = too_many_for_2x2.as_slice();
        assert!(RawBufferHeader::framed_read(&mut rdr).is_err());
        assert_eq!(rdr.len(), 5 * TILE_RECT_LEN);

        let mut too_many_global =
            make_header_prefix(3840, 2160, 3840 * 4, 1, 1, MAX_FRAME_TILES as u32 + 1).to_vec();
        unit_rect.write_framed(&mut too_many_global).unwrap();
        let mut rdr = too_many_global.as_slice();
        assert!(RawBufferHeader::framed_read(&mut rdr).is_err());
        assert_eq!(rdr.len(), TILE_RECT_LEN);

        assert!(
            RawBufferHeader::framed_read(
                &mut make_header_prefix(3840, 2160, 3840 * 4, 1, 1, u32::MAX).as_slice()
            )
            .is_err()
        );

        // Out-of-bounds TileRect in header must fail immediately on read.
        let mut oob_hdr = make_header_prefix(64, 64, 64 * 4, 1, 1, 1).to_vec();
        TileRect {
            x: 32,
            y: 0,
            w: 33,
            h: 64,
        }
        .write_framed(&mut oob_hdr)
        .unwrap();
        assert!(RawBufferHeader::framed_read(&mut oob_hdr.as_slice()).is_err());

        // Roundtrip all TilePayload variants across Xrgb8888 and Argb8888.
        let rect = TileRect {
            x: 16,
            y: 32,
            w: 4,
            h: 3,
        };
        let tile_rects = [rect];
        let opaque_tiles = [
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Palette {
                    has_alpha: false,
                    palette: vec![1, 2, 3, 4, 5, 6],
                    data: EncodedBytes::Uncompressed(vec![0x5A, 0x05]),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Palette {
                    has_alpha: false,
                    palette: vec![1; 17 * 3],
                    data: EncodedBytes::Zstd(vec![9, 8, 7]),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![0b00_10_01_00],
                    color: EncodedBytes::Uncompressed(vec![7u8; 4 * 3 * 3]),
                    alpha: AlphaChannel::Omitted,
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                    alpha: AlphaChannel::Omitted,
                }),
            },
        ];
        for tile in &opaque_tiles {
            for has_alpha in [false, true] {
                let mut wire = Vec::new();
                tile.write_framed(rect, has_alpha, &mut wire).unwrap();
                let decoded =
                    CompressedTile::read_framed(&tile_rects, has_alpha, &mut wire.as_slice())
                        .unwrap();
                assert_eq!(&decoded, tile);
            }
        }

        let translucent_tiles = [
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0x80])),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Palette {
                    has_alpha: true,
                    palette: vec![1, 2, 3, 0x40, 4, 5, 6, 0xFF],
                    data: EncodedBytes::Uncompressed(vec![0x5A, 0x05]),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![0],
                    color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                    alpha: AlphaChannel::Constant(0x80),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![0],
                    color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                    alpha: AlphaChannel::Uncompressed(vec![0x55; 12]),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::AosZstd {
                    predictors: vec![0],
                    color: EncodedBytes::Zstd(vec![1, 2, 3, 4]),
                    alpha: AlphaChannel::Zstd(vec![5, 6]),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    data: vec![0xFF, 0xD8, 0xAA, 0xFF, 0xD9],
                    alpha: AlphaChannel::Constant(0x80),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    data: vec![0xFF, 0xD8, 0xBB, 0xFF, 0xD9],
                    alpha: AlphaChannel::Uncompressed(vec![0x42; 12]),
                }),
            },
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    data: vec![0xFF, 0xD8, 0xCC, 0xFF, 0xD9],
                    alpha: AlphaChannel::Zstd(vec![7, 8, 9]),
                }),
            },
        ];
        for tile in &translucent_tiles {
            let mut wire = Vec::new();
            tile.write_framed(rect, true, &mut wire).unwrap();
            let decoded =
                CompressedTile::read_framed(&tile_rects, true, &mut wire.as_slice()).unwrap();
            assert_eq!(&decoded, tile);
            // Translucent payloads must fail on Xrgb8888 (both write and read).
            assert!(tile.write_framed(rect, false, &mut Vec::new()).is_err());
            assert!(CompressedTile::read_framed(&tile_rects, false, &mut wire.as_slice()).is_err());
        }

        // Out-of-range `tile_idx` must fail before reading payload.
        let mut oob_idx_wire = Vec::new();
        1u32.framed_write(&mut oob_idx_wire).unwrap();
        assert!(
            CompressedTile::read_framed(&tile_rects, true, &mut oob_idx_wire.as_slice()).is_err()
        );

        // Oversized TileRect (`> TILE_PIXELS`) must fail on `TileRect::read_framed`.
        let mut oversized_rect_wire = Vec::new();
        TileRect {
            x: 0,
            y: 0,
            w: 512,
            h: 512,
        }
        .write_framed(&mut oversized_rect_wire)
        .unwrap();
        assert!(TileRect::read_framed(&mut oversized_rect_wire.as_slice()).is_err());

        // Oversized Zstd length (`compress_bound(36) + 1`) with full payload bytes
        // present must fail BEFORE reading or allocating the payload.
        let max_zstd = zstd_safe::compress_bound(4 * 3 * 3);
        let mut oversized_zstd = Vec::new();
        0u32.framed_write(&mut oversized_zstd).unwrap();
        PAYLOAD_TAG_AOS_OPAQUE
            .framed_write(&mut oversized_zstd)
            .unwrap();
        oversized_zstd.push(0); // predictors (1 byte)
        1u8.framed_write(&mut oversized_zstd).unwrap(); // EncodedBytes::Zstd
        (max_zstd + 1).framed_write(&mut oversized_zstd).unwrap();
        let header_end = oversized_zstd.len();
        oversized_zstd.resize(header_end + max_zstd + 1, 0xAB);
        let mut rdr = oversized_zstd.as_slice();
        assert!(CompressedTile::read_framed(&tile_rects, false, &mut rdr).is_err());
        assert_eq!(rdr.len(), max_zstd + 1);

        // Wrong uncompressed length on AosZstd color must fail before allocating.
        let mut wrong_raw_len = Vec::new();
        0u32.framed_write(&mut wrong_raw_len).unwrap();
        PAYLOAD_TAG_AOS_OPAQUE
            .framed_write(&mut wrong_raw_len)
            .unwrap();
        wrong_raw_len.push(0);
        0u8.framed_write(&mut wrong_raw_len).unwrap();
        u32::MAX.framed_write(&mut wrong_raw_len).unwrap();
        assert!(
            CompressedTile::read_framed(&tile_rects, false, &mut wrong_raw_len.as_slice()).is_err()
        );

        // Invalid palette count tag `255` (`257` colors) must fail.
        let mut bad_pal_count = Vec::new();
        0u32.framed_write(&mut bad_pal_count).unwrap();
        PAYLOAD_TAG_PALETTE_OPAQUE
            .framed_write(&mut bad_pal_count)
            .unwrap();
        bad_pal_count.push(255);
        assert!(
            CompressedTile::read_framed(&tile_rects, false, &mut bad_pal_count.as_slice()).is_err()
        );

        // Invalid payload tag, EncodedBytes tag, and AlphaChannel tag.
        let mut bad_tag = Vec::new();
        0u32.framed_write(&mut bad_tag).unwrap();
        bad_tag.push(99);
        assert!(CompressedTile::read_framed(&tile_rects, true, &mut bad_tag.as_slice()).is_err());
        assert!(EncodedBytes::read_framed(16, &mut [9u8].as_slice()).is_err());
        assert!(AlphaChannel::read_framed(16, &mut [9u8].as_slice()).is_err());
        assert!(
            AlphaChannel::Omitted
                .write_framed(16, &mut Vec::new())
                .is_err()
        );
    }

    #[test]
    fn test_streaming_compressed_tiles_and_errors() {
        let rect0 = TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 10,
        };
        let rect1 = TileRect {
            x: 0,
            y: 20,
            w: 64,
            h: 6,
        };
        let header = RawBufferHeader {
            frame_seq: 1,
            client: ClientId(7),
            surface: WlSurfaceId(11),
            metadata: BufferMetadata {
                width: 64,
                height: 64,
                stride: 64 * 4 + 16,
                format: BufferFormat::Xrgb8888,
            },
            incremental: true,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            tile_rects: vec![rect0, rect1],
        };
        let tile0 = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
        };
        let tile1 = CompressedTile {
            tile_idx: 1,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0, 0],
                color: EncodedBytes::Zstd(vec![1, 2, 3, 4, 5]),
                alpha: AlphaChannel::Omitted,
            }),
        };
        assert_eq!(
            CompressedTiles {
                metadata: header.metadata,
                tile_rects: header.tile_rects.clone(),
                tiles: vec![tile0.clone(), tile1.clone()],
            }
            .size(),
            3 + 2 + 5
        );

        // `StreamingCompressedTiles::uncompressed_size` accounts for exact
        // `tile_rects` pixel area and `BufferFormat` channel count.
        let full_rect = vec![TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        }];
        for (format, rects, expected) in [
            (
                BufferFormat::Xrgb8888,
                header.tile_rects.clone(),
                16 * 64 * 3,
            ),
            (
                BufferFormat::Argb8888,
                header.tile_rects.clone(),
                16 * 64 * 4,
            ),
            (BufferFormat::Xrgb8888, full_rect.clone(), 64 * 64 * 3),
            (BufferFormat::Argb8888, full_rect, 64 * 64 * 4),
        ] {
            let (_tx_u, rx_u) = crossbeam_channel::unbounded();
            let mut h = header.clone();
            h.metadata.format = format;
            h.tile_rects = rects;
            let s = StreamingCompressedTiles {
                header: h,
                tiles: rx_u,
            };
            assert_eq!(s.uncompressed_size(), expected);
        }

        // Full 2-tile roundtrip (exercises `recv()` + `try_recv()` coalescing).
        let (tx, rx) = crossbeam_channel::unbounded();
        tx.send(tile0.clone()).unwrap();
        tx.send(tile1.clone()).unwrap();
        drop(tx);
        let streaming = StreamingCompressedTiles {
            header: header.clone(),
            tiles: rx,
        };
        let mut wire = Vec::new();
        let written_bytes = streaming.framed_write(&mut wire).unwrap();
        assert_eq!(written_bytes, 10);

        let mut received_header = None;
        let mut tiles_rx_opt = None;
        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
            received_header = Some(stream.header);
            tiles_rx_opt = Some(stream.tiles);
            Ok(())
        })
        .unwrap();
        assert_eq!(received_header.unwrap(), header);
        let received_tiles: Vec<CompressedTile> = tiles_rx_opt
            .unwrap()
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(received_tiles, vec![tile0.clone(), tile1]);

        // Verify immediate header flush, `MAX_COALESCED_TILE_BYTES` batch cap
        // (flushing after `t0 + t1` even with `t2` already queued), and
        // `try_recv()`-empty flush before `t3` arrives.
        struct FlushWriter {
            buf: Vec<u8>,
            flush_offsets: Vec<usize>,
            send_last_at: usize,
            deferred: Option<(crossbeam_channel::Sender<CompressedTile>, CompressedTile)>,
        }
        impl Write for FlushWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                self.flush_offsets.push(self.buf.len());
                if self.buf.len() >= self.send_last_at
                    && let Some((tx_last, last_tile)) = self.deferred.take()
                {
                    tx_last.send(last_tile).unwrap();
                }
                Ok(())
            }
        }

        let half_cap = MAX_COALESCED_TILE_BYTES / 2;
        let large_rects = [
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 256,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 0,
                y: 256,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 256,
                y: 256,
                w: 256,
                h: 256,
            },
        ];
        let pred_len = 256usize.div_ceil(4);
        let large0 = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0; pred_len],
                color: EncodedBytes::Zstd(vec![0xAA; half_cap - pred_len]),
                alpha: AlphaChannel::Omitted,
            }),
        };
        let large1 = CompressedTile {
            tile_idx: 1,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0; pred_len],
                color: EncodedBytes::Zstd(vec![0xBB; half_cap - pred_len]),
                alpha: AlphaChannel::Omitted,
            }),
        };
        let small2 = CompressedTile {
            tile_idx: 2,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([5, 6, 7, 0xFF])),
        };
        let small3 = CompressedTile {
            tile_idx: 3,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([8, 9, 10, 0xFF])),
        };
        assert_eq!(
            large0.compressed_len() + large1.compressed_len(),
            MAX_COALESCED_TILE_BYTES
        );

        let batch_header = RawBufferHeader {
            frame_seq: 2,
            client: ClientId(7),
            surface: WlSurfaceId(11),
            metadata: BufferMetadata {
                width: 512,
                height: 512,
                stride: 512 * 4,
                format: BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            tile_rects: large_rects.to_vec(),
        };
        let mut expected_hdr_wire = Vec::new();
        batch_header.framed_write(&mut expected_hdr_wire).unwrap();
        let mut expected_b1 = expected_hdr_wire.clone();
        TILE_STREAM_TILE.framed_write(&mut expected_b1).unwrap();
        large0
            .write_framed(large_rects[0], false, &mut expected_b1)
            .unwrap();
        TILE_STREAM_TILE.framed_write(&mut expected_b1).unwrap();
        large1
            .write_framed(large_rects[1], false, &mut expected_b1)
            .unwrap();
        let mut expected_b2 = expected_b1.clone();
        TILE_STREAM_TILE.framed_write(&mut expected_b2).unwrap();
        small2
            .write_framed(large_rects[2], false, &mut expected_b2)
            .unwrap();
        let mut expected_b3 = expected_b2.clone();
        TILE_STREAM_TILE.framed_write(&mut expected_b3).unwrap();
        small3
            .write_framed(large_rects[3], false, &mut expected_b3)
            .unwrap();

        let (tx_batch, rx_batch) = crossbeam_channel::unbounded();
        tx_batch.send(large0).unwrap();
        tx_batch.send(large1).unwrap();
        tx_batch.send(small2).unwrap();
        let mut writer = FlushWriter {
            buf: Vec::new(),
            flush_offsets: Vec::new(),
            send_last_at: expected_b2.len(),
            deferred: Some((tx_batch, small3)),
        };
        let batch_written = StreamingCompressedTiles {
            header: batch_header,
            tiles: rx_batch,
        }
        .framed_write(&mut writer)
        .unwrap();
        assert_eq!(batch_written, MAX_COALESCED_TILE_BYTES + 6);
        assert_eq!(
            writer.flush_offsets,
            vec![
                expected_hdr_wire.len(),
                expected_b1.len(),
                expected_b2.len(),
                expected_b3.len(),
            ]
        );
        assert_eq!(writer.buf, expected_b3);

        // Dropped sender before `n_tiles` are sent must return `Err`.
        for sent_before_drop in [0usize, 1usize] {
            let (tx_short, rx_short) = crossbeam_channel::unbounded();
            for _ in 0..sent_before_drop {
                tx_short.send(tile0.clone()).unwrap();
            }
            drop(tx_short);
            let short_stream = StreamingCompressedTiles {
                header: header.clone(),
                tiles: rx_short,
            };
            assert!(short_stream.framed_write(&mut Vec::new()).is_err());
        }

        // Mid-stream truncation after 1 of 2 tiles must return `Err` AND forward an `Err` item.
        let mut truncated_wire = Vec::new();
        header.framed_write(&mut truncated_wire).unwrap();
        TILE_STREAM_TILE.framed_write(&mut truncated_wire).unwrap();
        tile0
            .write_framed(rect0, false, &mut truncated_wire)
            .unwrap();
        let mut truncated_rx_opt = None;
        assert!(
            CompressedTileStream::read_from_stream(&mut truncated_wire.as_slice(), |stream| {
                truncated_rx_opt = Some(stream.tiles);
                Ok(())
            })
            .is_err()
        );
        let items: Vec<Result<CompressedTile>> = truncated_rx_opt.unwrap().into_iter().collect();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap(), &tile0);
        assert!(items[1].is_err());

        // Early drop of `stream.tiles` must still drain all `n_tiles` off `stream`.
        let mut wire_with_trailer = wire.clone();
        wire_with_trailer.push(0xFE);
        let mut reader = wire_with_trailer.as_slice();
        CompressedTileStream::read_from_stream(&mut reader, |stream| {
            drop(stream.tiles);
            Ok(())
        })
        .unwrap();
        assert_eq!(reader, &[0xFE]);

        // Returning `Err` from `on_stream` must abort immediately after reading `RawBufferHeader`.
        let mut header_only = Vec::new();
        header.framed_write(&mut header_only).unwrap();
        let mut err_reader = wire.as_slice();
        assert!(
            CompressedTileStream::read_from_stream(&mut err_reader, |_| {
                bail!("consumer rejected stream")
            })
            .is_err()
        );
        assert_eq!(err_reader, &wire[header_only.len()..]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_object_compressor_roundtrip_and_errors() {
        let mut comp = ObjectCompressor::new(1).unwrap();
        let mut decomp = ObjectDecompressor::new().unwrap();

        let mut oversized_raw = Vec::new();
        (MAX_RAW_OBJECT_BYTES + 1)
            .framed_write(&mut oversized_raw)
            .unwrap();
        0u8.framed_write(&mut oversized_raw).unwrap();
        oversized_raw.resize(oversized_raw.len() + MAX_RAW_OBJECT_BYTES + 1, 0xAB);
        assert!(
            decomp
                .read_framed_with(&mut oversized_raw.as_slice(), |_| Ok(()))
                .is_err()
        );
        assert!(decomp.output_buf.is_empty());

        let small: Vec<u8> = (0..512).map(|i| (i % 251) as u8).collect();
        let boundary = vec![0x5Au8; MAX_RAW_OBJECT_BYTES];
        let above_boundary: Vec<u8> = (0..MAX_RAW_OBJECT_BYTES + 1)
            .map(|i| (i % 251) as u8)
            .collect();
        let large: Vec<u8> = (0..16_384).map(|i| ((i * 7 + 3) % 256) as u8).collect();

        for payload in [&small, &boundary, &above_boundary, &large, &small] {
            let mut wire = Vec::new();
            let written = comp.write_framed(payload, &mut wire).unwrap();
            let expect_compressed = payload.len() > MAX_RAW_OBJECT_BYTES;
            assert_eq!(wire[4], u8::from(expect_compressed));
            assert_eq!(
                written,
                if expect_compressed {
                    wire.len() - 9
                } else {
                    payload.len()
                }
            );
            let mut reader = wire.as_slice();
            let out = decomp
                .read_framed_with(&mut reader, |slice| Ok(slice.to_vec()))
                .unwrap();
            assert_eq!(&out, payload);
            assert!(reader.is_empty());
        }

        let mut mismatched_len = Vec::new();
        comp.write_framed(&large, &mut mismatched_len).unwrap();
        assert_eq!(mismatched_len[4], 1);
        mismatched_len[0..4].copy_from_slice(&(large.len() as u32 + 64).to_be_bytes());
        assert!(
            decomp
                .read_framed_with(&mut mismatched_len.as_slice(), |_| Ok(()))
                .is_err()
        );
        assert_eq!(decomp.output_buf.len(), large.len());

        let big = vec![0u8; 1024 * 1024];
        let mut no_size_comp = Compressor::new(1).unwrap();
        no_size_comp
            .set_parameter(zstd_safe::CParameter::ContentSizeFlag(false))
            .unwrap();
        let no_size_payload = no_size_comp.compress(&big).unwrap();
        let mut no_size_wire = Vec::new();
        big.len().framed_write(&mut no_size_wire).unwrap();
        1u8.framed_write(&mut no_size_wire).unwrap();
        no_size_payload
            .len()
            .framed_write(&mut no_size_wire)
            .unwrap();
        no_size_wire.extend_from_slice(&no_size_payload);
        assert!(
            decomp
                .read_framed_with(&mut no_size_wire.as_slice(), |_| Ok(()))
                .is_err()
        );
        assert_eq!(decomp.output_buf.len(), large.len());

        let mut short_compressed = Vec::new();
        comp.write_framed(&large, &mut short_compressed).unwrap();
        short_compressed[5..9].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(
            decomp
                .read_framed_with(&mut short_compressed.as_slice(), |_| Ok(()))
                .is_err()
        );

        let mut bad_tag = Vec::new();
        16usize.framed_write(&mut bad_tag).unwrap();
        9u8.framed_write(&mut bad_tag).unwrap();
        assert!(
            decomp
                .read_framed_with(&mut bad_tag.as_slice(), |_| Ok(()))
                .is_err()
        );
    }

    #[test]
    fn test_compression_mode_and_jpeg_subsamp() {
        assert_eq!(JpegSubsamp::default(), JpegSubsamp::Sub444);
        assert_eq!(CompressionMode::default(), CompressionMode::Lossless);
        assert_eq!(
            CompressionMode::hybrid_default(),
            CompressionMode::Hybrid {
                quality: 90,
                subsamp: JpegSubsamp::Sub444,
            }
        );

        for (s, subsamp, tj) in [
            ("444", JpegSubsamp::Sub444, turbojpeg::Subsamp::None),
            ("422", JpegSubsamp::Sub422, turbojpeg::Subsamp::Sub2x1),
            ("420", JpegSubsamp::Sub420, turbojpeg::Subsamp::Sub2x2),
        ] {
            assert_eq!(JpegSubsamp::from_str(s).unwrap(), subsamp);
            assert_eq!(subsamp.to_string(), s);
            assert_eq!(turbojpeg::Subsamp::from(subsamp), tj);
        }
        for bad in ["", "411", "440", "gray", "Sub444"] {
            assert!(JpegSubsamp::from_str(bad).is_err());
        }

        assert!(CompressionMode::Lossless.validate().is_ok());
        assert!(CompressionMode::hybrid_default().validate().is_ok());
        assert!(
            CompressionMode::Hybrid {
                quality: 1,
                subsamp: JpegSubsamp::Sub420,
            }
            .validate()
            .is_ok()
        );
        assert!(
            CompressionMode::Hybrid {
                quality: 100,
                subsamp: JpegSubsamp::Sub422,
            }
            .validate()
            .is_ok()
        );
        for bad_q in [0u8, 101, 255] {
            assert!(
                CompressionMode::Hybrid {
                    quality: bad_q,
                    subsamp: JpegSubsamp::Sub444,
                }
                .validate()
                .is_err()
            );
        }
    }

    #[test]
    fn test_jpeg_and_split_framing_and_bounds() {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let parent_256 = tr(256, 0, 256, 256);
        let parent_256x128 = tr(0, 256, 256, 128);
        let small_128 = tr(0, 0, 128, 128);

        // 4-quadrant Split roundtrip (mixed Solid + Palette + AosZstd + Jpeg).
        let split4 = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: tr(256, 0, 128, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
                SubTile {
                    rect: tr(384, 0, 128, 128),
                    payload: LeafPayload::Jpeg {
                        data: vec![0xFF, 0xD8, 0x01, 0xFF, 0xD9],
                        alpha: AlphaChannel::Omitted,
                    },
                },
                SubTile {
                    rect: tr(256, 128, 128, 128),
                    payload: LeafPayload::Palette {
                        has_alpha: false,
                        palette: vec![10, 20, 30, 40, 50, 60],
                        data: EncodedBytes::Zstd(vec![1, 2, 3]),
                    },
                },
                SubTile {
                    rect: tr(384, 128, 128, 128),
                    payload: LeafPayload::Jpeg {
                        data: vec![0xFF, 0xD8, 0x02, 0xFF, 0xD9],
                        alpha: AlphaChannel::Constant(0x80),
                    },
                },
            ]),
        };
        let mut wire = Vec::new();
        split4.write_framed(parent_256, true, &mut wire).unwrap();
        // Translucent sub-tile fails on Xrgb8888 (both write and read).
        assert!(
            split4
                .write_framed(parent_256, false, &mut Vec::new())
                .is_err()
        );
        assert!(CompressedTile::read_framed(&[parent_256], false, &mut wire.as_slice()).is_err());
        let decoded =
            CompressedTile::read_framed(&[parent_256], true, &mut wire.as_slice()).unwrap();
        assert_eq!(decoded, split4);

        // 2-quadrant Split on `256x128` roundtrip.
        let split2 = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: tr(0, 256, 128, 128),
                    payload: LeafPayload::Solid([9, 8, 7, 0xFF]),
                },
                SubTile {
                    rect: tr(128, 256, 128, 128),
                    payload: LeafPayload::Jpeg {
                        data: vec![0xFF, 0xD8, 0xFF, 0xD9],
                        alpha: AlphaChannel::Omitted,
                    },
                },
            ]),
        };
        let mut wire2 = Vec::new();
        split2
            .write_framed(parent_256x128, false, &mut wire2)
            .unwrap();
        assert_eq!(
            CompressedTile::read_framed(&[parent_256x128], false, &mut wire2.as_slice()).unwrap(),
            split2
        );

        // Oversized JPEG length (`max_jpeg_bytes + 1`) rejected BEFORE reading/allocating payload.
        let small_px = small_128.checked_pixels().unwrap();
        let over_jpeg = max_jpeg_bytes(small_px) + 1;
        let mut bad_jpeg_wire = Vec::new();
        0u32.framed_write(&mut bad_jpeg_wire).unwrap();
        PAYLOAD_TAG_JPEG_OPAQUE
            .framed_write(&mut bad_jpeg_wire)
            .unwrap();
        over_jpeg.framed_write(&mut bad_jpeg_wire).unwrap();
        let hdr_len = bad_jpeg_wire.len();
        bad_jpeg_wire.resize(hdr_len + 16, 0xCD);
        let mut rdr = bad_jpeg_wire.as_slice();
        assert!(CompressedTile::read_framed(&[small_128], false, &mut rdr).is_err());
        assert_eq!(rdr.len(), 16);

        // Empty JPEG payload rejected on both write and read.
        let empty_jpeg = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Jpeg {
                data: Vec::new(),
                alpha: AlphaChannel::Omitted,
            }),
        };
        assert!(
            empty_jpeg
                .write_framed(small_128, false, &mut Vec::new())
                .is_err()
        );
        let mut empty_jpeg_wire = Vec::new();
        0u32.framed_write(&mut empty_jpeg_wire).unwrap();
        PAYLOAD_TAG_JPEG_OPAQUE
            .framed_write(&mut empty_jpeg_wire)
            .unwrap();
        0u32.framed_write(&mut empty_jpeg_wire).unwrap();
        assert!(
            CompressedTile::read_framed(&[small_128], false, &mut empty_jpeg_wire.as_slice())
                .is_err()
        );

        // Split on non-splittable `<= 128x128` tile rejected before reading count.
        let mut nonsplit_wire = Vec::new();
        0u32.framed_write(&mut nonsplit_wire).unwrap();
        PAYLOAD_TAG_SPLIT.framed_write(&mut nonsplit_wire).unwrap();
        2u8.framed_write(&mut nonsplit_wire).unwrap();
        let mut rdr = nonsplit_wire.as_slice();
        assert!(CompressedTile::read_framed(&[small_128], false, &mut rdr).is_err());
        assert_eq!(rdr.len(), 1);

        // Invalid Split count (`0`, `1`, `5`) rejected BEFORE reading sub-tiles.
        for bad_count in [0u8, 1, 5, 255] {
            let mut bad_cnt_wire = Vec::new();
            0u32.framed_write(&mut bad_cnt_wire).unwrap();
            PAYLOAD_TAG_SPLIT.framed_write(&mut bad_cnt_wire).unwrap();
            bad_count.framed_write(&mut bad_cnt_wire).unwrap();
            bad_cnt_wire.extend_from_slice(&[0xEE; 16]);
            let mut rdr = bad_cnt_wire.as_slice();
            assert!(CompressedTile::read_framed(&[parent_256], false, &mut rdr).is_err());
            assert_eq!(rdr.len(), 16);
        }

        // Nested Split (tag `PAYLOAD_TAG_SPLIT` inside a SubTile) must fail!
        let mut nested_wire = Vec::new();
        0u32.framed_write(&mut nested_wire).unwrap();
        PAYLOAD_TAG_SPLIT.framed_write(&mut nested_wire).unwrap();
        2u8.framed_write(&mut nested_wire).unwrap();
        tr(0, 256, 128, 128).write_framed(&mut nested_wire).unwrap();
        PAYLOAD_TAG_SPLIT.framed_write(&mut nested_wire).unwrap();
        assert!(
            CompressedTile::read_framed(&[parent_256x128], false, &mut nested_wire.as_slice())
                .is_err()
        );

        // Out-of-bounds, overlapping, and incomplete-coverage Splits must fail on read and validate.
        for bad_subs in [
            // Out of bounds (`x` shifted past parent right edge)
            vec![
                SubTile {
                    rect: tr(0, 256, 128, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
                SubTile {
                    rect: tr(129, 256, 128, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
            ],
            // Overlapping sub-tiles whose summed area equals parent area (only overlap check catches this).
            vec![
                SubTile {
                    rect: tr(0, 256, 160, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
                SubTile {
                    rect: tr(64, 256, 96, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
            ],
            // Incomplete coverage (hole in parent)
            vec![
                SubTile {
                    rect: tr(0, 256, 128, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
                SubTile {
                    rect: tr(128, 256, 127, 128),
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
            ],
        ] {
            assert!(validate_split_rects(parent_256x128, &bad_subs).is_err());
            let mut bad_wire = Vec::new();
            0u32.framed_write(&mut bad_wire).unwrap();
            PAYLOAD_TAG_SPLIT.framed_write(&mut bad_wire).unwrap();
            (bad_subs.len() as u8).framed_write(&mut bad_wire).unwrap();
            for sub in &bad_subs {
                sub.rect.write_framed(&mut bad_wire).unwrap();
                sub.payload
                    .write_framed(
                        sub.rect,
                        sub.rect.checked_pixels().unwrap(),
                        false,
                        &mut bad_wire,
                    )
                    .unwrap();
            }
            assert!(
                CompressedTile::read_framed(&[parent_256x128], false, &mut bad_wire.as_slice())
                    .is_err()
            );
        }
    }

    #[test]
    fn test_copy_rects_framing_and_malformed_bounds() {
        let meta = BufferMetadata {
            width: 1920,
            height: 1080,
            stride: 1920 * 4,
            format: BufferFormat::Xrgb8888,
        };

        // Roundtrip vertical, horizontal, 2D diagonal, and multi-pane (up to MAX_COPY_RECTS)
        // CopyRects, both with and without dirty tiles.
        let vertical_up = CopyRect {
            src_x: 0,
            src_y: 116,
            dst_x: 0,
            dst_y: 80,
            w: 1920,
            h: 964,
        };
        let vertical_down = CopyRect {
            src_x: 300,
            src_y: 60,
            dst_x: 300,
            dst_y: 180,
            w: 1608,
            h: 880,
        };
        let horiz_left = CopyRect {
            src_x: 128,
            src_y: 40,
            dst_x: 0,
            dst_y: 40,
            w: 1792,
            h: 1000,
        };
        let diagonal = CopyRect {
            src_x: 200,
            src_y: 150,
            dst_x: 104,
            dst_y: 86,
            w: 1200,
            h: 700,
        };
        let four_panes = vec![
            CopyRect {
                src_x: 0,
                src_y: 64,
                dst_x: 0,
                dst_y: 0,
                w: 900,
                h: 400,
            },
            CopyRect {
                src_x: 960,
                src_y: 0,
                dst_x: 960,
                dst_y: 64,
                w: 900,
                h: 400,
            },
            CopyRect {
                src_x: 80,
                src_y: 540,
                dst_x: 0,
                dst_y: 540,
                w: 820,
                h: 500,
            },
            CopyRect {
                src_x: 1000,
                src_y: 600,
                dst_x: 1100,
                dst_y: 650,
                w: 700,
                h: 400,
            },
        ];

        assert!(vertical_up.is_pure_vertical());
        assert!(!vertical_up.is_pure_horizontal());
        assert_eq!(vertical_up.dx(), 0);
        assert_eq!(vertical_up.dy(), -36);
        assert!(horiz_left.is_pure_horizontal());
        assert!(!horiz_left.is_pure_vertical());
        assert_eq!(horiz_left.dx(), -128);
        assert_eq!(horiz_left.dy(), 0);
        assert!(!diagonal.is_pure_vertical());
        assert!(!diagonal.is_pure_horizontal());
        assert_eq!(diagonal.dx(), -96);
        assert_eq!(diagonal.dy(), -64);

        for (rects, tiles) in [
            (
                vec![vertical_up],
                vec![TileRect {
                    x: 0,
                    y: 1024,
                    w: 256,
                    h: 56,
                }],
            ),
            (vec![vertical_down], vec![]),
            (vec![horiz_left], vec![]),
            (vec![diagonal], vec![]),
            (four_panes.clone(), vec![]),
        ] {
            validate_copy_rects(&rects, 1920, 1080).unwrap();
            for &cr in &rects {
                let dst = cr.dst_rect();
                assert_eq!(
                    cr.dst_damage_rect(),
                    Rectangle::new(dst.x as i32, dst.y as i32, dst.w as i32, dst.h as i32)
                );
            }
            let hdr = RawBufferHeader {
                frame_seq: 77,
                client: ClientId(5),
                surface: WlSurfaceId(9),
                metadata: meta,
                incremental: true,
                copy_rects: rects.clone(),
                reset_tile_cache: None,
                tile_rects: tiles.clone(),
            };
            let mut wire = Vec::new();
            hdr.framed_write(&mut wire).unwrap();
            assert_eq!(
                wire.len(),
                RAW_BUFFER_HEADER_LEN
                    + 1
                    + rects.len() * COPY_RECT_LEN
                    + tiles.len() * TILE_RECT_LEN
            );
            assert_eq!(wire[37], HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
            let decoded = RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap();
            assert_eq!(decoded, hdr);
        }

        // Non-copy header adds zero wire bytes (still 42 B fixed prefix).
        let plain_hdr = RawBufferHeader {
            frame_seq: 78,
            client: ClientId(5),
            surface: WlSurfaceId(9),
            metadata: meta,
            incremental: true,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            tile_rects: vec![],
        };
        let mut plain_wire = Vec::new();
        plain_hdr.framed_write(&mut plain_wire).unwrap();
        assert_eq!(plain_wire.len(), RAW_BUFFER_HEADER_LEN);

        // Non-incremental header with `copy_rects` must fail on write AND read.
        let valid_cr = CopyRect {
            src_x: 0,
            src_y: 16,
            dst_x: 0,
            dst_y: 0,
            w: 640,
            h: 464,
        };
        let bad_non_inc = RawBufferHeader {
            frame_seq: 1,
            client: ClientId(1),
            surface: WlSurfaceId(1),
            metadata: meta,
            incremental: false,
            copy_rects: vec![valid_cr],
            reset_tile_cache: None,
            tile_rects: vec![],
        };
        assert!(bad_non_inc.framed_write(&mut Vec::new()).is_err());

        // Malformed CopyRect bounds: zero displacement, zero w/h, out-of-bounds src/dst,
        // and u32::MAX arithmetic overflows.
        let bad_rects = [
            CopyRect {
                src_x: 10,
                src_y: 20,
                dst_x: 10,
                dst_y: 20,
                w: 640,
                h: 480,
            },
            CopyRect {
                src_x: 0,
                src_y: 10,
                dst_x: 0,
                dst_y: 0,
                w: 0,
                h: 480,
            },
            CopyRect {
                src_x: 0,
                src_y: 10,
                dst_x: 0,
                dst_y: 0,
                w: 640,
                h: 0,
            },
            CopyRect {
                src_x: 1900,
                src_y: 0,
                dst_x: 0,
                dst_y: 0,
                w: 21,
                h: 480,
            },
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 1900,
                dst_y: 0,
                w: 21,
                h: 480,
            },
            CopyRect {
                src_x: 0,
                src_y: 1000,
                dst_x: 0,
                dst_y: 0,
                w: 640,
                h: 81,
            },
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 0,
                dst_y: 1000,
                w: 640,
                h: 81,
            },
            CopyRect {
                src_x: u32::MAX,
                src_y: 0,
                dst_x: 0,
                dst_y: 0,
                w: 1,
                h: 480,
            },
            CopyRect {
                src_x: 0,
                src_y: u32::MAX,
                dst_x: 0,
                dst_y: 0,
                w: 640,
                h: 1,
            },
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: u32::MAX,
                dst_y: 0,
                w: 1,
                h: 480,
            },
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 0,
                dst_y: u32::MAX,
                w: 640,
                h: 1,
            },
        ];

        let make_raw_prefix = |w: i32, h: i32, flags: u8| {
            let mut wire = [0u8; RAW_BUFFER_HEADER_LEN].to_vec();
            wire[24..28].copy_from_slice(&w.to_be_bytes());
            wire[28..32].copy_from_slice(&h.to_be_bytes());
            wire[32..36].copy_from_slice(&(w * 4).to_be_bytes());
            wire[36] = 1; // Xrgb8888
            wire[37] = flags;
            wire[38..42].copy_from_slice(&0u32.to_be_bytes());
            wire
        };

        for bad_cr in bad_rects {
            assert!(bad_cr.validate_in_bounds(1920, 1080).is_err());
            let mut wire =
                make_raw_prefix(1920, 1080, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
            wire.push(1);
            bad_cr.write_framed(&mut wire).unwrap();
            assert!(
                RawBufferHeader::framed_read(&mut wire.as_slice()).is_err(),
                "expected error for malformed CopyRect {bad_cr:?}"
            );
        }

        // Overlapping dst rects, dst/src aliasing, and overlapping footprints must fail
        // on both write and read!
        let bad_pairs = [
            // Direct dst overlap
            vec![
                CopyRect {
                    src_x: 0,
                    src_y: 64,
                    dst_x: 0,
                    dst_y: 0,
                    w: 500,
                    h: 400,
                },
                CopyRect {
                    src_x: 400,
                    src_y: 64,
                    dst_x: 400,
                    dst_y: 0,
                    w: 500,
                    h: 400,
                },
            ],
            // Disjoint dsts, but cr0.dst overlaps cr1.src (aliasing!)
            vec![
                CopyRect {
                    src_x: 0,
                    src_y: 0,
                    dst_x: 400,
                    dst_y: 0,
                    w: 300,
                    h: 300,
                },
                CopyRect {
                    src_x: 400,
                    src_y: 0,
                    dst_x: 800,
                    dst_y: 0,
                    w: 300,
                    h: 300,
                },
            ],
            // Disjoint src/dst rects, but bounding-box footprints overlap
            vec![
                CopyRect {
                    src_x: 0,
                    src_y: 0,
                    dst_x: 600,
                    dst_y: 600,
                    w: 200,
                    h: 200,
                },
                CopyRect {
                    src_x: 600,
                    src_y: 0,
                    dst_x: 0,
                    dst_y: 600,
                    w: 200,
                    h: 200,
                },
            ],
        ];
        for pair in bad_pairs {
            assert!(validate_copy_rects(&pair, 1920, 1080).is_err());
            let bad_hdr = RawBufferHeader {
                frame_seq: 2,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: true,
                copy_rects: pair.clone(),
                reset_tile_cache: None,
                tile_rects: vec![],
            };
            assert!(bad_hdr.framed_write(&mut Vec::new()).is_err());
            let mut wire =
                make_raw_prefix(1920, 1080, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
            wire.push(pair.len() as u8);
            for cr in pair {
                cr.write_framed(&mut wire).unwrap();
            }
            assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
        }

        // Count == 0 and count > MAX_COPY_RECTS must fail on write (count > MAX) and read.
        let mut five_panes = four_panes;
        five_panes.push(CopyRect {
            src_x: 1870,
            src_y: 0,
            dst_x: 1870,
            dst_y: 10,
            w: 50,
            h: 50,
        });
        assert!(validate_copy_rects(&five_panes, 1920, 1080).is_err());
        for bad_count in [0u8, (MAX_COPY_RECTS + 1) as u8, 255u8] {
            let mut wire =
                make_raw_prefix(1920, 1080, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
            wire.push(bad_count);
            for _ in 0..bad_count.min(6) {
                valid_cr.write_framed(&mut wire).unwrap();
            }
            assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
        }

        // Invalid flags (`0x02` = non-incremental + copy_rects, `0x08`/`0x10` = reserved bits)
        // and truncated payload must fail cleanly.
        for bad_flag in [HEADER_FLAG_COPY_RECTS, 0x08, 0x10, 0xFF] {
            let mut wire = make_raw_prefix(640, 480, bad_flag);
            wire.push(1);
            valid_cr.write_framed(&mut wire).unwrap();
            assert!(RawBufferHeader::framed_read(&mut wire.as_slice()).is_err());
        }
        let mut truncated =
            make_raw_prefix(640, 480, HEADER_FLAG_INCREMENTAL | HEADER_FLAG_COPY_RECTS);
        truncated.push(1);
        truncated.extend_from_slice(&[0u8; 10]);
        assert!(RawBufferHeader::framed_read(&mut truncated.as_slice()).is_err());
    }

    #[test]
    fn test_tile_cache_framing_and_malformed_bounds() {
        // 0. `TileCacheConfig` constructors, validation, clamping, and derived bounds.
        assert!(!TileCacheConfig::DISABLED.is_enabled());
        assert_eq!(TileCacheConfig::DISABLED.slot_id_limit(), 0);
        assert_eq!(TileCacheConfig::DISABLED.small_budget_bytes(), 0);
        assert!(TileCacheConfig::DISABLED.validate().is_ok());
        assert!(TileCacheConfig::DEFAULT.is_enabled());
        assert_eq!(
            TileCacheConfig::DEFAULT.l2_budget_bytes as usize,
            DEFAULT_TILE_CACHE_L2_BYTES
        );
        assert_eq!(TileCacheConfig::DEFAULT.max_slots, 131_072);
        assert_eq!(
            TileCacheConfig::DEFAULT.slot_id_limit(),
            131_072 + MAX_FRAME_CACHE_PUTS
        );
        assert_eq!(TileCacheConfig::from_l2_bytes(0), TileCacheConfig::DISABLED);
        assert_eq!(
            TileCacheConfig::from_l2_bytes(usize::MAX).l2_budget_bytes as usize,
            MAX_TILE_CACHE_L2_BYTES
        );
        assert_eq!(
            TileCacheConfig::from_l2_bytes(usize::MAX).max_slots as usize,
            MAX_TILE_CACHE_SLOTS
        );
        assert_eq!(
            TileCacheConfig {
                l2_budget_bytes: u32::MAX,
                max_slots: u32::MAX,
            }
            .clamped(),
            TileCacheConfig {
                l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32,
                max_slots: MAX_TILE_CACHE_SLOTS as u32,
            }
        );
        assert_eq!(
            TileCacheConfig {
                l2_budget_bytes: 0,
                max_slots: 128,
            }
            .clamped(),
            TileCacheConfig::DISABLED
        );
        assert_eq!(
            TileCacheConfig {
                l2_budget_bytes: 1024,
                max_slots: 0,
            }
            .clamped(),
            TileCacheConfig::DISABLED
        );
        for bad_cfg in [
            TileCacheConfig {
                l2_budget_bytes: 0,
                max_slots: 1,
            },
            TileCacheConfig {
                l2_budget_bytes: 1024,
                max_slots: 0,
            },
            TileCacheConfig {
                l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32 + 1,
                max_slots: 64,
            },
            TileCacheConfig {
                l2_budget_bytes: 1024,
                max_slots: MAX_TILE_CACHE_SLOTS as u32 + 1,
            },
        ] {
            assert!(bad_cfg.validate().is_err());
        }

        let meta = BufferMetadata {
            width: 512,
            height: 512,
            stride: 512 * 4,
            format: BufferFormat::Argb8888,
        };
        let rect_256 = TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        };
        let rect_128 = TileRect {
            x: 256,
            y: 0,
            w: 128,
            h: 128,
        };

        // 1. Header roundtrip with `reset_tile_cache: Some(cfg)` (enabled & disabled).
        for cfg in [
            TileCacheConfig::DEFAULT,
            TileCacheConfig::DISABLED,
            TileCacheConfig::new(16 * 1024 * 1024, 8192).unwrap(),
        ] {
            let reset_hdr = RawBufferHeader {
                frame_seq: 1,
                client: ClientId(2),
                surface: WlSurfaceId(3),
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(cfg),
                tile_rects: vec![rect_256],
            };
            let mut wire = Vec::new();
            reset_hdr.framed_write(&mut wire).unwrap();
            assert_eq!(wire.len(), RAW_BUFFER_HEADER_LEN + 8 + TILE_RECT_LEN);
            assert_eq!(wire[37], HEADER_FLAG_RESET_TILE_CACHE);
            assert_eq!(
                RawBufferHeader::framed_read(&mut wire.as_slice()).unwrap(),
                reset_hdr
            );
        }

        // Malformed `reset_tile_cache` rejected on both write and read.
        let bad_reset_cfg = TileCacheConfig {
            l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32 + 1,
            max_slots: 64,
        };
        let bad_reset_hdr = RawBufferHeader {
            frame_seq: 1,
            client: ClientId(2),
            surface: WlSurfaceId(3),
            metadata: meta,
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: Some(bad_reset_cfg),
            tile_rects: Vec::new(),
        };
        assert!(bad_reset_hdr.framed_write(&mut Vec::new()).is_err());

        let mut bad_reset_wire = [0u8; RAW_BUFFER_HEADER_LEN].to_vec();
        bad_reset_wire[24..28].copy_from_slice(&512i32.to_be_bytes());
        bad_reset_wire[28..32].copy_from_slice(&512i32.to_be_bytes());
        bad_reset_wire[32..36].copy_from_slice(&(512i32 * 4).to_be_bytes());
        bad_reset_wire[36] = 1;
        bad_reset_wire[37] = HEADER_FLAG_RESET_TILE_CACHE;
        bad_reset_wire.extend_from_slice(&bad_reset_cfg.l2_budget_bytes.to_be_bytes());
        bad_reset_wire.extend_from_slice(&bad_reset_cfg.max_slots.to_be_bytes());
        assert!(RawBufferHeader::framed_read(&mut bad_reset_wire.as_slice()).is_err());
        // Truncated 8-byte config must also fail.
        assert!(
            RawBufferHeader::framed_read(&mut &bad_reset_wire[..RAW_BUFFER_HEADER_LEN + 4])
                .is_err()
        );

        // 2. Roundtrip 24-bit `CacheHit` (all 5 regions, including `slot_id > 1024`)
        //    and `CachePut` (`small` + `main` on Leaf & Split).
        for slot_id in [0u32, 1024, 65_536, (MAX_WIRE_TILE_CACHE_SLOTS - 1) as u32] {
            for region in [
                CacheHitRegion::Full,
                CacheHitRegion::TopLeft,
                CacheHitRegion::TopRight,
                CacheHitRegion::BottomLeft,
                CacheHitRegion::BottomRight,
            ] {
                let target_rect = if region == CacheHitRegion::Full {
                    rect_256
                } else {
                    rect_128
                };
                let hit = CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::CacheHit(CacheHitRef { slot_id, region }),
                };
                let mut w = Vec::new();
                hit.write_framed(target_rect, true, &mut w).unwrap();
                assert_eq!(w.len(), 4 + 1 + 3);
                let dec =
                    CompressedTile::read_framed(&[target_rect], true, &mut w.as_slice()).unwrap();
                assert_eq!(dec, hit);
            }
        }

        for put in [
            CachePut::small(42),
            CachePut::main(42),
            CachePut::small(100_000),
            CachePut::main((MAX_WIRE_TILE_CACHE_SLOTS - 1) as u32),
        ] {
            let put_solid = CompressedTile {
                tile_idx: 0,
                cache_put: Some(put),
                payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
            };
            let mut w = Vec::new();
            put_solid.write_framed(rect_128, false, &mut w).unwrap();
            assert_eq!(w.len(), 4 + 1 + 3 + 3);
            assert_eq!(
                put_solid.payload.l2_cached_bytes(),
                3 + L2_SLOT_OVERHEAD_BYTES
            );
            assert_eq!(
                CompressedTile::read_framed(&[rect_128], false, &mut w.as_slice()).unwrap(),
                put_solid
            );
            assert!(put_solid.payload.validate_put(rect_128, false).is_ok());
        }

        let put_split = CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::main(20_000)),
            payload: TilePayload::Split(vec![
                SubTile {
                    rect: TileRect {
                        x: 0,
                        y: 0,
                        w: 128,
                        h: 256,
                    },
                    payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
                },
                SubTile {
                    rect: TileRect {
                        x: 128,
                        y: 0,
                        w: 128,
                        h: 256,
                    },
                    payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
                },
            ]),
        };
        let mut ws = Vec::new();
        put_split.write_framed(rect_256, false, &mut ws).unwrap();
        assert_eq!(
            CompressedTile::read_framed(&[rect_256], false, &mut ws.as_slice()).unwrap(),
            put_split
        );
        assert!(put_split.payload.validate_put(rect_256, false).is_ok());

        // `normalize_origin` shifts Split sub-rects relative to `(0, 0)` without changing `l2_cached_bytes`.
        let mut shifted = TilePayload::Split(vec![
            SubTile {
                rect: TileRect {
                    x: 256,
                    y: 512,
                    w: 128,
                    h: 256,
                },
                payload: LeafPayload::Solid([1, 2, 3, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 384,
                    y: 512,
                    w: 128,
                    h: 256,
                },
                payload: LeafPayload::Solid([4, 5, 6, 0xFF]),
            },
        ]);
        let bytes_before = shifted.l2_cached_bytes();
        shifted.normalize_origin(256, 512);
        assert_eq!(shifted.l2_cached_bytes(), bytes_before);
        assert_eq!(shifted, put_split.payload);

        // 3. Reject malformed `CacheHit` / `CachePut` combinations on write & read.
        // CacheHit + CachePut together.
        assert!(
            CompressedTile {
                tile_idx: 0,
                cache_put: Some(CachePut::small(0)),
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 0,
                    region: CacheHitRegion::Full,
                }),
            }
            .write_framed(rect_128, false, &mut Vec::new())
            .is_err()
        );
        // Out-of-range `cache_put` slot_id.
        assert!(
            CompressedTile {
                tile_idx: 0,
                cache_put: Some(CachePut::small(MAX_WIRE_TILE_CACHE_SLOTS as u32)),
                payload: TilePayload::Leaf(LeafPayload::Solid([0, 0, 0, 0xFF])),
            }
            .write_framed(rect_128, false, &mut Vec::new())
            .is_err()
        );
        // Out-of-range `CacheHit` slot_id.
        assert!(
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: MAX_WIRE_TILE_CACHE_SLOTS as u32,
                    region: CacheHitRegion::Full,
                }),
            }
            .write_framed(rect_128, false, &mut Vec::new())
            .is_err()
        );
        // Quadrant `CacheHitRegion` targeting a `256x256` rect must fail.
        assert!(
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 0,
                    region: CacheHitRegion::TopLeft,
                }),
            }
            .write_framed(rect_256, false, &mut Vec::new())
            .is_err()
        );

        // Wire-level malformed checks:
        // - `PAYLOAD_FLAG_CACHE_PUT | PAYLOAD_TAG_CACHE_HIT`
        let mut hit_with_put = Vec::new();
        0u32.framed_write(&mut hit_with_put).unwrap();
        (PAYLOAD_FLAG_CACHE_PUT | PAYLOAD_TAG_CACHE_HIT)
            .framed_write(&mut hit_with_put)
            .unwrap();
        write_u24(0, &mut hit_with_put).unwrap();
        assert!(
            CompressedTile::read_framed(&[rect_128], false, &mut hit_with_put.as_slice()).is_err()
        );

        // - `PAYLOAD_FLAG_CACHE_PUT_MAIN` without `PAYLOAD_FLAG_CACHE_PUT`
        let mut main_without_put = Vec::new();
        0u32.framed_write(&mut main_without_put).unwrap();
        (PAYLOAD_FLAG_CACHE_PUT_MAIN | PAYLOAD_TAG_SOLID_OPAQUE)
            .framed_write(&mut main_without_put)
            .unwrap();
        main_without_put.extend_from_slice(&[1, 2, 3]);
        assert!(
            CompressedTile::read_framed(&[rect_128], false, &mut main_without_put.as_slice())
                .is_err()
        );

        // - Invalid `CacheHitRef` region bits (`5`, `7`), out-of-range slot, and > 24-bit raw
        assert!(CacheHitRef::from_u24(0x0100_0000).is_err());
        for bad_packed in [
            5u32 << CACHE_REGION_SHIFT,
            7u32 << CACHE_REGION_SHIFT,
            MAX_WIRE_TILE_CACHE_SLOTS as u32,
        ] {
            assert!(CacheHitRef::from_u24(bad_packed).is_err());
            let mut bw = Vec::new();
            0u32.framed_write(&mut bw).unwrap();
            PAYLOAD_TAG_CACHE_HIT.framed_write(&mut bw).unwrap();
            write_u24(bad_packed, &mut bw).unwrap();
            assert!(CompressedTile::read_framed(&[rect_128], false, &mut bw.as_slice()).is_err());
        }

        // - Wire `CachePut` with `slot_id == MAX_WIRE_TILE_CACHE_SLOTS`
        let mut bad_put = Vec::new();
        0u32.framed_write(&mut bad_put).unwrap();
        (PAYLOAD_FLAG_CACHE_PUT | PAYLOAD_TAG_SOLID_OPAQUE)
            .framed_write(&mut bad_put)
            .unwrap();
        write_u24(MAX_WIRE_TILE_CACHE_SLOTS as u32, &mut bad_put).unwrap();
        bad_put.extend_from_slice(&[1, 2, 3]);
        assert!(CompressedTile::read_framed(&[rect_128], false, &mut bad_put.as_slice()).is_err());

        // - Wire quadrant `CacheHit` for a `256x256` rect
        let mut quad_on_256 = Vec::new();
        0u32.framed_write(&mut quad_on_256).unwrap();
        PAYLOAD_TAG_CACHE_HIT
            .framed_write(&mut quad_on_256)
            .unwrap();
        let packed_quad = CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::BottomRight,
        }
        .to_u24()
        .unwrap();
        write_u24(packed_quad, &mut quad_on_256).unwrap();
        assert!(
            CompressedTile::read_framed(&[rect_256], false, &mut quad_on_256.as_slice()).is_err()
        );
    }

    #[test]
    fn test_streaming_compressed_tiles_interleave_and_invalid_marker() {
        let rect0 = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };
        let rect1 = TileRect {
            x: 16,
            y: 0,
            w: 16,
            h: 16,
        };
        let tile0 = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
        };
        let tile1 = CompressedTile {
            tile_idx: 1,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
        };

        // 1. Zero-tile stream writes only RawBufferHeader (zero marker bytes).
        let empty_header = RawBufferHeader {
            frame_seq: 1,
            client: ClientId(1),
            surface: WlSurfaceId(2),
            metadata: BufferMetadata {
                width: 32,
                height: 16,
                stride: 32 * 4,
                format: BufferFormat::Xrgb8888,
            },
            incremental: true,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            tile_rects: Vec::new(),
        };
        let mut expected_hdr = Vec::new();
        empty_header.framed_write(&mut expected_hdr).unwrap();
        let (_tx0, rx0) = crossbeam_channel::unbounded();
        let mut empty_wire = Vec::new();
        let empty_written = StreamingCompressedTiles {
            header: empty_header.clone(),
            tiles: rx0,
        }
        .framed_write(&mut empty_wire)
        .unwrap();
        assert_eq!(empty_written, 0);
        assert_eq!(empty_wire, expected_hdr);
        let mut got_empty_tiles = None;
        CompressedTileStream::read_from_stream_with_interleave(
            &mut empty_wire.as_slice(),
            |stream| {
                assert_eq!(stream.header, empty_header);
                got_empty_tiles = Some(stream.tiles);
                Ok(())
            },
            |_| bail!("unexpected interleaved object on 0-tile frame"),
        )
        .unwrap();
        assert!(got_empty_tiles.unwrap().into_iter().next().is_none());

        // 2. Multi-object interleaving before tile0 and between tile0 and tile1.
        let header = RawBufferHeader {
            frame_seq: 2,
            client: ClientId(1),
            surface: WlSurfaceId(2),
            metadata: BufferMetadata {
                width: 32,
                height: 16,
                stride: 32 * 4,
                format: BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            tile_rects: vec![rect0, rect1],
        };
        let (tx, rx) = crossbeam_channel::unbounded();
        tx.send(tile0.clone()).unwrap();
        tx.send(tile1.clone()).unwrap();
        drop(tx);
        let mut wire = Vec::new();
        let mut call_idx = 0usize;
        let written = StreamingCompressedTiles {
            header: header.clone(),
            tiles: rx,
        }
        .framed_write_with_interleave(&mut wire, None, |stream| {
            call_idx += 1;
            if call_idx == 1 {
                TILE_STREAM_INTERLEAVED_OBJECT.framed_write(stream)?;
                101u32.framed_write(stream)?;
                TILE_STREAM_INTERLEAVED_OBJECT.framed_write(stream)?;
                102u32.framed_write(stream)?;
                Ok(true)
            } else if call_idx == 2 {
                TILE_STREAM_INTERLEAVED_OBJECT.framed_write(stream)?;
                201u32.framed_write(stream)?;
                Ok(true)
            } else {
                Ok(false)
            }
        })
        .unwrap();
        assert_eq!(written, tile0.compressed_len() + tile1.compressed_len());

        // Plain `read_from_stream` rejects interleaved objects.
        assert!(CompressedTileStream::read_from_stream(&mut wire.as_slice(), |_| Ok(())).is_err());

        // `read_from_stream_with_interleave` delivers all interleaved objects
        // and all tiles bit-exact.
        let mut interleaved = Vec::new();
        let mut tiles_rx = None;
        CompressedTileStream::read_from_stream_with_interleave(
            &mut wire.as_slice(),
            |stream| {
                assert_eq!(stream.header, header);
                tiles_rx = Some(stream.tiles);
                Ok(())
            },
            |stream| {
                interleaved.push(u32::framed_read(stream)?);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(interleaved, vec![101, 102, 201]);
        let decoded_tiles: Vec<CompressedTile> = tiles_rx
            .unwrap()
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(decoded_tiles, vec![tile0.clone(), tile1]);

        // 3. Error returned by `on_interleaved_object` propagates to return
        // value and `tiles_rx`.
        let mut err_tiles_rx = None;
        assert!(
            CompressedTileStream::read_from_stream_with_interleave(
                &mut wire.as_slice(),
                |stream| {
                    err_tiles_rx = Some(stream.tiles);
                    Ok(())
                },
                |_| bail!("interleave handler error"),
            )
            .is_err()
        );
        let err_items: Vec<Result<CompressedTile>> = err_tiles_rx.unwrap().into_iter().collect();
        assert_eq!(err_items.len(), 1);
        assert!(err_items[0].is_err());

        // 4. Invalid tile stream marker is rejected and forwarded to `tiles_rx`.
        let mut bad_marker_wire = Vec::new();
        header.framed_write(&mut bad_marker_wire).unwrap();
        TILE_STREAM_TILE.framed_write(&mut bad_marker_wire).unwrap();
        tile0
            .write_framed(rect0, false, &mut bad_marker_wire)
            .unwrap();
        2u8.framed_write(&mut bad_marker_wire).unwrap();
        let mut bad_rx = None;
        assert!(
            CompressedTileStream::read_from_stream_with_interleave(
                &mut bad_marker_wire.as_slice(),
                |stream| {
                    bad_rx = Some(stream.tiles);
                    Ok(())
                },
                |_| Ok(()),
            )
            .is_err()
        );
        let bad_items: Vec<Result<CompressedTile>> = bad_rx.unwrap().into_iter().collect();
        assert_eq!(bad_items.len(), 2);
        assert_eq!(bad_items[0].as_ref().unwrap(), &tile0);
        assert!(bad_items[1].is_err());
    }

    fn assert_tile_exact_capacity(tile: &CompressedTile) {
        match &tile.payload {
            TilePayload::Leaf(LeafPayload::AosZstd {
                predictors,
                color,
                alpha,
            }) => {
                assert_eq!(predictors.capacity(), predictors.len());
                match color {
                    EncodedBytes::Zstd(v) | EncodedBytes::Uncompressed(v) => {
                        assert_eq!(v.capacity(), v.len());
                    },
                }
                match alpha {
                    AlphaChannel::Omitted | AlphaChannel::Constant(_) => {},
                    AlphaChannel::Zstd(v) | AlphaChannel::Uncompressed(v) => {
                        assert_eq!(v.capacity(), v.len());
                    },
                }
            },
            TilePayload::Leaf(LeafPayload::Jpeg { data, alpha }) => {
                assert_eq!(data.capacity(), data.len());
                match alpha {
                    AlphaChannel::Omitted | AlphaChannel::Constant(_) => {},
                    AlphaChannel::Zstd(v) | AlphaChannel::Uncompressed(v) => {
                        assert_eq!(v.capacity(), v.len());
                    },
                }
            },
            TilePayload::Leaf(LeafPayload::Palette { palette, data, .. }) => {
                assert_eq!(palette.capacity(), palette.len());
                match data {
                    EncodedBytes::Zstd(v) | EncodedBytes::Uncompressed(v) => {
                        assert_eq!(v.capacity(), v.len());
                    },
                }
            },
            other => panic!("unexpected payload in exact-capacity test: {other:?}"),
        }
    }

    fn exact_capacity_test_tiles() -> (TileRect, Vec<(CompressedTile, bool)>) {
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        };
        let tiles = vec![
            (
                CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::AosZstd {
                        predictors: vec![3; 64],
                        color: EncodedBytes::Zstd(vec![0x11; 65_537]),
                        alpha: AlphaChannel::Omitted,
                    }),
                },
                false,
            ),
            (
                CompressedTile {
                    tile_idx: 0,
                    cache_put: Some(CachePut::small(7)),
                    payload: TilePayload::Leaf(LeafPayload::AosZstd {
                        predictors: vec![1; 64],
                        color: EncodedBytes::Zstd(vec![0x44; 160_000]),
                        alpha: AlphaChannel::Zstd(vec![0x55; 65_600]),
                    }),
                },
                true,
            ),
            (
                CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::AosZstd {
                        predictors: vec![2; 64],
                        color: EncodedBytes::Uncompressed(vec![0x22; TILE_PIXELS * 3]),
                        alpha: AlphaChannel::Uncompressed(vec![0x66; TILE_PIXELS]),
                    }),
                },
                true,
            ),
            (
                CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Jpeg {
                        data: vec![0x33; 180_000],
                        alpha: AlphaChannel::Omitted,
                    }),
                },
                false,
            ),
            (
                CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::Leaf(LeafPayload::Palette {
                        has_alpha: false,
                        palette: vec![0x77; 256 * 3],
                        data: EncodedBytes::Uncompressed(vec![0x88; TILE_PIXELS]),
                    }),
                },
                false,
            ),
        ];
        (rect, tiles)
    }

    #[test]
    fn test_read_exact_bounded_capacity_and_untrusted_cap() {
        struct ChunkedReader<'a> {
            data: &'a [u8],
            pos: usize,
            max_chunk: usize,
        }

        impl Read for ChunkedReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let rem = self.data.len() - self.pos;
                if rem == 0 {
                    return Ok(0);
                }
                let n = rem.min(buf.len()).min(self.max_chunk);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }

        let lengths = [
            0usize,
            1,
            100,
            TILE_PIXELS,
            TILE_PIXELS + 1,
            131_073,
            TILE_PIXELS * 3,
        ];
        for len in lengths {
            let payload: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(31) ^ (i >> 8)) as u8)
                .collect();
            let max_chunk = if len <= 100 { 13 } else { 1000 };

            let mut reader = ChunkedReader {
                data: &payload,
                pos: 0,
                max_chunk,
            };
            let decoded = read_exact_vec(&mut reader, len).unwrap();
            assert_eq!(decoded, payload);
            assert_eq!(
                decoded.capacity(),
                decoded.len(),
                "expected exact capacity for len={len}"
            );

            // Exact-slice fast path also preserves exact capacity.
            let mut slice = payload.as_slice();
            let decoded_slice = read_exact_vec(&mut slice, len).unwrap();
            assert_eq!(decoded_slice, payload);
            assert_eq!(decoded_slice.capacity(), decoded_slice.len());

            if len > 0 {
                let mut short_bounded = ChunkedReader {
                    data: &payload[..len - 1],
                    pos: 0,
                    max_chunk,
                };
                assert!(read_exact_vec(&mut short_bounded, len).is_err());

                let mut short_capped = ChunkedReader {
                    data: &payload[..len - 1],
                    pos: 0,
                    max_chunk,
                };
                assert!(read_exact_vec_capped(&mut short_capped, len).is_err());
            }
        }

        let (rect, tiles) = exact_capacity_test_tiles();
        for (tile, has_alpha) in &tiles {
            let mut wire = Vec::new();
            tile.write_framed(rect, *has_alpha, &mut wire).unwrap();

            // Multi-chunk reader (1000 B chunks) exercises repeated `read_to_end`
            // reads without over-allocating or doubling capacity beyond `len`.
            let mut reader = ChunkedReader {
                data: &wire,
                pos: 0,
                max_chunk: 1000,
            };
            let decoded = CompressedTile::read_framed(&[rect], *has_alpha, &mut reader).unwrap();
            assert_eq!(decoded, *tile);
            assert_tile_exact_capacity(&decoded);

            // Truncated stream (1 byte short) must return an error.
            let mut short_reader = ChunkedReader {
                data: &wire[..wire.len() - 1],
                pos: 0,
                max_chunk: 1000,
            };
            assert!(CompressedTile::read_framed(&[rect], *has_alpha, &mut short_reader).is_err());
        }

        // Unbounded `Vec::<u8>::framed_read` keeps `TILE_PIXELS` initial-cap
        // protection against huge forged lengths on truncated streams.
        for forged_len in [0x4000_0000u32, u32::MAX] {
            let mut forged = Vec::new();
            forged_len.framed_write(&mut forged).unwrap();
            forged.extend_from_slice(&[1, 2, 3, 4]);
            assert!(Vec::<u8>::framed_read(&mut forged.as_slice()).is_err());
        }

        // Valid > TILE_PIXELS payloads still round-trip through `Vec::<u8>::framed_read`.
        let large = vec![0xA5u8; TILE_PIXELS + 4096];
        let mut wire = Vec::new();
        large.framed_write(&mut wire).unwrap();
        let mut reader = ChunkedReader {
            data: &wire,
            pos: 0,
            max_chunk: 1000,
        };
        assert_eq!(Vec::<u8>::framed_read(&mut reader).unwrap(), large);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_read_exact_bounded_capacity_unix_stream() {
        use std::io::BufReader;
        use std::os::unix::net::UnixStream;
        use std::thread;

        let lengths = [
            0usize,
            1,
            100,
            TILE_PIXELS,
            TILE_PIXELS + 1,
            131_073,
            TILE_PIXELS * 3,
        ];
        let (rect, tiles) = exact_capacity_test_tiles();
        let expected_payloads: Vec<Vec<u8>> = lengths
            .iter()
            .map(|&len| {
                (0..len)
                    .map(|i| (i.wrapping_mul(17) ^ (i >> 7)) as u8)
                    .collect()
            })
            .collect();
        let writer_payloads = expected_payloads.clone();
        let writer_tiles = tiles.clone();

        let (mut tx, rx) = UnixStream::pair().unwrap();
        let writer = thread::spawn(move || {
            for payload in &writer_payloads {
                tx.write_all(payload).unwrap();
            }
            for (tile, has_alpha) in &writer_tiles {
                tile.write_framed(rect, *has_alpha, &mut tx).unwrap();
            }
        });

        let mut reader = BufReader::with_capacity(256 * 1024, rx);
        for expected in &expected_payloads {
            let decoded = read_exact_vec(&mut reader, expected.len()).unwrap();
            assert_eq!(decoded, *expected);
            assert_eq!(
                decoded.capacity(),
                decoded.len(),
                "expected exact capacity over BufReader<UnixStream> for len={}",
                expected.len()
            );
        }
        for (tile, has_alpha) in &tiles {
            let decoded = CompressedTile::read_framed(&[rect], *has_alpha, &mut reader).unwrap();
            assert_eq!(decoded, *tile);
            assert_tile_exact_capacity(&decoded);
        }
        writer.join().unwrap();
    }
}

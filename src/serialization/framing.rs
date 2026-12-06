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
pub use crate::serialization::wayland::VideoCodec;
pub use crate::serialization::wayland::VideoColorSpace;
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
    /// Monotonic tile-cache sequence number assigned by `wprsd` to each frame
    /// that participates in the active RAM tile-cache session (`0` when the
    /// tile cache is disabled or untracked).
    pub cache_seq: u64,
    pub tile_rects: Vec<TileRect>,
}

const RAW_BUFFER_HEADER_LEN: usize = 42;
const HEADER_FLAG_INCREMENTAL: u8 = 0x01;
const HEADER_FLAG_COPY_RECTS: u8 = 0x02;
const HEADER_FLAG_RESET_TILE_CACHE: u8 = 0x04;
const HEADER_FLAG_CACHE_SEQ: u8 = 0x08;
const HEADER_FLAGS_VALID: u8 = HEADER_FLAG_INCREMENTAL
    | HEADER_FLAG_COPY_RECTS
    | HEADER_FLAG_RESET_TILE_CACHE
    | HEADER_FLAG_CACHE_SEQ;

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
        if self.cache_seq != 0 {
            flags |= HEADER_FLAG_CACHE_SEQ;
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
        if self.cache_seq != 0 {
            stream
                .write_all(&self.cache_seq.to_be_bytes())
                .location(loc!())?;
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
        let has_cache_seq = (flags & HEADER_FLAG_CACHE_SEQ) != 0;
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
        let cache_seq = if has_cache_seq {
            let mut seq_buf = [0u8; 8];
            stream.read_exact(&mut seq_buf).location(loc!())?;
            let seq = u64::from_be_bytes(seq_buf);
            if seq == 0 {
                bail!("invalid RawBufferHeader cache_seq: 0 with HEADER_FLAG_CACHE_SEQ set");
            }
            seq
        } else {
            0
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
            cache_seq,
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

#[inline]
fn zstd_compress_bound(src_size: usize) -> usize {
    #[cfg(not(miri))]
    {
        zstd_safe::compress_bound(src_size)
    }
    #[cfg(miri)]
    {
        // Pure-arithmetic equivalent of libzstd's `ZSTD_COMPRESSBOUND` macro
        // so framing bounds tests run under Miri without calling C FFI.
        #[cfg(target_pointer_width = "64")]
        const ZSTD_MAX_INPUT_SIZE: usize = 0xFF00_FF00_FF00_FF00;
        #[cfg(not(target_pointer_width = "64"))]
        const ZSTD_MAX_INPUT_SIZE: usize = 0xFF00_FF00;
        if src_size >= ZSTD_MAX_INPUT_SIZE {
            0
        } else {
            let margin = if src_size < (128 << 10) {
                ((128 << 10) - src_size) >> 11
            } else {
                0
            };
            src_size + (src_size >> 8) + margin
        }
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
                let max_len = zstd_compress_bound(expected_uncompressed_len);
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
                let max_len = zstd_compress_bound(expected_uncompressed_len);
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
                let max_len = zstd_compress_bound(expected_pixels);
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
                let max_len = zstd_compress_bound(expected_pixels);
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
        quality: u8,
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
            Self::Jpeg { data, alpha, .. } => 1 + data.len() + alpha.payload_len(),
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
            Self::Jpeg { data, alpha, .. } => {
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
            Self::Jpeg {
                quality,
                data,
                alpha,
            } => {
                if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(quality) {
                    bail!(
                        "invalid JPEG quality {quality}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
                    );
                }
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
            Self::Jpeg {
                quality,
                data,
                alpha,
            } => {
                if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(quality) {
                    bail!(
                        "invalid JPEG quality {quality}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
                    );
                }
                let max_bytes = max_jpeg_bytes(pixels);
                if data.is_empty() || data.len() > max_bytes {
                    bail!(
                        "invalid JPEG payload len {} (expected 1..={max_bytes})",
                        data.len()
                    );
                }
                if matches!(alpha, AlphaChannel::Omitted) {
                    write_tag(PAYLOAD_TAG_JPEG_OPAQUE, stream)?;
                    quality.framed_write(stream).location(loc!())?;
                    data.framed_write(stream).location(loc!())?;
                } else {
                    if !has_alpha {
                        bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
                    }
                    write_tag(PAYLOAD_TAG_JPEG_ALPHA, stream)?;
                    quality.framed_write(stream).location(loc!())?;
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
                let quality = u8::framed_read(stream).location(loc!())?;
                if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&quality) {
                    bail!(
                        "invalid JPEG quality {quality}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
                    );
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
                Ok(Self::Jpeg {
                    quality,
                    data,
                    alpha,
                })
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
            Self::Jpeg {
                quality,
                data,
                alpha,
            } => f
                .debug_struct("Jpeg")
                .field("quality", quality)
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

/// Per-tile stream marker indicating the server displaced this client
/// mid-`RawBuffer` and is terminating the stream immediately.
pub const TILE_STREAM_DISPLACED: u8 = 2;

/// Action returned by the high-priority interleave callback inside
/// [`StreamingCompressedTiles::framed_write_with_interleave`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileInterleaveAction {
    None,
    FlushedObjects,
    Displaced,
}

/// Completion outcome of [`StreamingCompressedTiles::framed_write_with_interleave`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileStreamWriteOutcome {
    /// All planned tiles were written with the reported compressed byte count.
    Completed(usize),
    /// The connection was displaced mid-frame and [`TILE_STREAM_DISPLACED`] was
    /// written and flushed.
    Displaced,
}

/// Completion outcome of [`CompressedTileStream::read_from_stream_with_interleave`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileStreamReadOutcome {
    /// All planned tiles were read and forwarded to `tiles_rx`.
    Completed,
    /// The peer terminated the stream early with [`TILE_STREAM_DISPLACED`].
    Displaced,
}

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
) -> Result<Option<CompressedTile>>
where
    W: Write,
    F: FnMut(&mut W) -> Result<TileInterleaveAction>,
{
    loop {
        let Some(notify_rx) = *high_notify else {
            return tiles
                .recv()
                .map(Some)
                .context(loc!(), "tile sender dropped before sending all tiles");
        };
        // Clear any stale notification token, then re-check `drain_high`
        // before blocking in `select!` so a concurrent high-priority send or
        // displacement cannot be missed.
        match notify_rx.try_recv() {
            Ok(()) | Err(crossbeam_channel::TryRecvError::Empty) => {},
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                *high_notify = None;
                match drain_high(stream).location(loc!())? {
                    TileInterleaveAction::None => {},
                    TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
                    TileInterleaveAction::Displaced => return Ok(None),
                }
                continue;
            },
        }
        match drain_high(stream).location(loc!())? {
            TileInterleaveAction::None => {},
            TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
            TileInterleaveAction::Displaced => return Ok(None),
        }
        crossbeam_channel::select! {
            recv(tiles) -> tile_res => {
                return tile_res
                    .map(Some)
                    .context(loc!(), "tile sender dropped before sending all tiles");
            },
            recv(notify_rx) -> notify_res => {
                if notify_res.is_err() {
                    *high_notify = None;
                }
                match drain_high(stream).location(loc!())? {
                    TileInterleaveAction::None => {},
                    TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
                    TileInterleaveAction::Displaced => return Ok(None),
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
        match self
            .framed_write_with_interleave(stream, None, |_| Ok(TileInterleaveAction::None))
            .location(loc!())?
        {
            TileStreamWriteOutcome::Completed(bytes) => Ok(bytes),
            TileStreamWriteOutcome::Displaced => {
                unreachable!("non-displaceable framed_write cannot return Displaced")
            },
        }
    }

    /// Streams `RawBufferHeader` followed by marker-framed tiles, invoking
    /// `drain_high` at every tile boundary (and while waiting for tiles when
    /// `high_notify` is provided) so high-priority objects can interleave
    /// immediately with a `TILE_STREAM_INTERLEAVED_OBJECT` marker or abort
    /// cleanly with [`TILE_STREAM_DISPLACED`] if the peer is displaced.
    pub fn framed_write_with_interleave<W, F>(
        self,
        stream: &mut W,
        mut high_notify: Option<&Receiver<()>>,
        mut drain_high: F,
    ) -> Result<TileStreamWriteOutcome>
    where
        W: Write,
        F: FnMut(&mut W) -> Result<TileInterleaveAction>,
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
            match drain_high(stream).location(loc!())? {
                TileInterleaveAction::None => {},
                TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
                TileInterleaveAction::Displaced => {
                    TILE_STREAM_DISPLACED
                        .framed_write(stream)
                        .location(loc!())?;
                    stream.flush().location(loc!())?;
                    return Ok(TileStreamWriteOutcome::Displaced);
                },
            }

            let tile = match self.tiles.try_recv() {
                Ok(tile) => tile,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    bail!("tile sender dropped before sending all tiles");
                },
                Err(crossbeam_channel::TryRecvError::Empty) => {
                    let Some(tile) = recv_tile_or_interleave(
                        &self.tiles,
                        stream,
                        &mut high_notify,
                        &mut drain_high,
                    )
                    .location(loc!())?
                    else {
                        TILE_STREAM_DISPLACED
                            .framed_write(stream)
                            .location(loc!())?;
                        stream.flush().location(loc!())?;
                        return Ok(TileStreamWriteOutcome::Displaced);
                    };
                    match drain_high(stream).location(loc!())? {
                        TileInterleaveAction::None => {},
                        TileInterleaveAction::FlushedObjects => stream.flush().location(loc!())?,
                        TileInterleaveAction::Displaced => {
                            TILE_STREAM_DISPLACED
                                .framed_write(stream)
                                .location(loc!())?;
                            stream.flush().location(loc!())?;
                            return Ok(TileStreamWriteOutcome::Displaced);
                        },
                    }
                    tile
                },
            };

            let mut batch_bytes =
                write_stream_tile(&tile, tile_rects, has_alpha, stream).location(loc!())?;
            total_compressed_size += batch_bytes;
            remaining -= 1;

            while remaining > 0 && batch_bytes < MAX_COALESCED_TILE_BYTES {
                match drain_high(stream).location(loc!())? {
                    TileInterleaveAction::None => {},
                    TileInterleaveAction::FlushedObjects => {
                        stream.flush().location(loc!())?;
                        batch_bytes = 0;
                    },
                    TileInterleaveAction::Displaced => {
                        TILE_STREAM_DISPLACED
                            .framed_write(stream)
                            .location(loc!())?;
                        stream.flush().location(loc!())?;
                        return Ok(TileStreamWriteOutcome::Displaced);
                    },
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

        Ok(TileStreamWriteOutcome::Completed(total_compressed_size))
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
        match Self::read_from_stream_with_interleave(stream, on_stream, |_| {
            bail!("unexpected interleaved object in raw CompressedTileStream")
        })
        .location(loc!())?
        {
            TileStreamReadOutcome::Completed => Ok(()),
            TileStreamReadOutcome::Displaced => {
                bail!("unexpected displaced marker in raw CompressedTileStream")
            },
        }
    }

    pub fn read_from_stream_with_interleave<R: Read, F, G>(
        stream: &mut R,
        on_stream: F,
        mut on_interleaved_object: G,
    ) -> Result<TileStreamReadOutcome>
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
                    TILE_STREAM_DISPLACED => {
                        drop(tiles_tx);
                        return Ok(TileStreamReadOutcome::Displaced);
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
        Ok(TileStreamReadOutcome::Completed)
    }
}

/// Fixed big-endian byte length of a [`VideoFrame`] wire header.
pub const VIDEO_FRAME_HEADER_LEN: usize = 52;

/// Maximum accepted [`VideoFrame`] encoded bitstream payload size (`16 MiB`).
pub const MAX_VIDEO_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum accepted [`VideoFrame`] encoded width (`16384` px).
pub const MAX_VIDEO_ENCODED_WIDTH: u32 = 16_384;

/// Maximum accepted [`VideoFrame`] encoded height (`8704` px).
pub const MAX_VIDEO_ENCODED_HEIGHT: u32 = 8_704;

/// Maximum accepted [`VideoFrame`] encoded pixel count (`33.5M` px, covering 8K).
pub const MAX_VIDEO_ENCODED_PIXELS: u64 = 33_554_432;

const VIDEO_FRAME_FLAG_KEYFRAME: u8 = 0x01;

/// Wire header and opaque codec bitstream for one video-mode frame belonging to
/// a single `wl_surface` or `wl_subsurface`.
#[derive(Clone, Eq, PartialEq)]
pub struct VideoFrame {
    pub frame_seq: u64,
    pub client: ClientId,
    pub surface: WlSurfaceId,
    /// Native display `wl_shm` metadata (`(metadata.width, metadata.height)`).
    pub metadata: BufferMetadata,
    pub codec: VideoCodec,
    pub color_space: VideoColorSpace,
    pub encoded_width: u32,
    pub encoded_height: u32,
    pub is_keyframe: bool,
    /// Opaque codec bitstream payload (e.g., AV1 OBU temporal unit).
    pub payload: Vec<u8>,
}

impl fmt::Debug for VideoFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoFrame")
            .field("frame_seq", &self.frame_seq)
            .field("client", &self.client)
            .field("surface", &self.surface)
            .field("metadata", &self.metadata)
            .field("codec", &self.codec)
            .field("color_space", &self.color_space)
            .field("encoded_width", &self.encoded_width)
            .field("encoded_height", &self.encoded_height)
            .field("is_keyframe", &self.is_keyframe)
            .field("payload_len", &self.payload.len())
            .finish()
    }
}

impl VideoFrame {
    fn validate_dimensions(
        metadata: &BufferMetadata,
        encoded_width: u32,
        encoded_height: u32,
        payload_len: usize,
    ) -> Result<()> {
        metadata.validate().location(loc!())?;
        let display_w = metadata.width as u32;
        let display_h = metadata.height as u32;
        if encoded_width == 0
            || encoded_height == 0
            || encoded_width > MAX_VIDEO_ENCODED_WIDTH
            || encoded_height > MAX_VIDEO_ENCODED_HEIGHT
        {
            bail!("Invalid VideoFrame encoded dimensions: {encoded_width}x{encoded_height}.");
        }
        let encoded_pixels = u64::from(encoded_width).saturating_mul(u64::from(encoded_height));
        if encoded_pixels > MAX_VIDEO_ENCODED_PIXELS {
            bail!(
                "VideoFrame encoded pixel count {encoded_pixels} exceeds limit {MAX_VIDEO_ENCODED_PIXELS}."
            );
        }
        if encoded_width > display_w || encoded_height > display_h {
            bail!(
                "VideoFrame encoded dimensions {encoded_width}x{encoded_height} exceed display dimensions {display_w}x{display_h}."
            );
        }
        if payload_len == 0 || payload_len > MAX_VIDEO_FRAME_PAYLOAD_BYTES {
            bail!(
                "Invalid VideoFrame payload length {payload_len}: expected 1..={MAX_VIDEO_FRAME_PAYLOAD_BYTES}."
            );
        }
        Ok(())
    }

    /// Validates all header dimensions, metadata bounds, and payload size.
    pub fn validate(&self) -> Result<()> {
        Self::validate_dimensions(
            &self.metadata,
            self.encoded_width,
            self.encoded_height,
            self.payload.len(),
        )
    }

    /// Returns total serialized wire bytes (`VIDEO_FRAME_HEADER_LEN + payload.len()`).
    #[inline]
    pub fn wire_bytes(&self) -> u64 {
        (VIDEO_FRAME_HEADER_LEN + self.payload.len()) as u64
    }
}

impl Framed for VideoFrame {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.validate().location(loc!())?;
        let payload_len = u32::try_from(self.payload.len())
            .context(loc!(), "VideoFrame payload length exceeds u32")?;
        let format_tag: u8 = match self.metadata.format {
            BufferFormat::Argb8888 => 0,
            BufferFormat::Xrgb8888 => 1,
        };
        let codec_tag: u8 = self.codec.into();
        let color_space_tag: u8 = self.color_space.into();
        let flags: u8 = if self.is_keyframe {
            VIDEO_FRAME_FLAG_KEYFRAME
        } else {
            0
        };

        let mut hdr = [0u8; VIDEO_FRAME_HEADER_LEN];
        hdr[0..8].copy_from_slice(&self.frame_seq.to_be_bytes());
        hdr[8..16].copy_from_slice(&self.client.0.to_be_bytes());
        hdr[16..24].copy_from_slice(&self.surface.0.to_be_bytes());
        hdr[24..28].copy_from_slice(&self.metadata.width.to_be_bytes());
        hdr[28..32].copy_from_slice(&self.metadata.height.to_be_bytes());
        hdr[32..36].copy_from_slice(&self.metadata.stride.to_be_bytes());
        hdr[36] = format_tag;
        hdr[37] = codec_tag;
        hdr[38] = color_space_tag;
        hdr[39] = flags;
        hdr[40..44].copy_from_slice(&self.encoded_width.to_be_bytes());
        hdr[44..48].copy_from_slice(&self.encoded_height.to_be_bytes());
        hdr[48..52].copy_from_slice(&payload_len.to_be_bytes());

        stream.write_all(&hdr).location(loc!())?;
        stream.write_all(&self.payload).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let mut hdr = [0u8; VIDEO_FRAME_HEADER_LEN];
        stream.read_exact(&mut hdr).location(loc!())?;

        let frame_seq = u64::from_be_bytes(hdr[0..8].try_into().unwrap());
        let client = ClientId(u64::from_be_bytes(hdr[8..16].try_into().unwrap()));
        let surface = WlSurfaceId(u64::from_be_bytes(hdr[16..24].try_into().unwrap()));
        let width = i32::from_be_bytes(hdr[24..28].try_into().unwrap());
        let height = i32::from_be_bytes(hdr[28..32].try_into().unwrap());
        let stride = i32::from_be_bytes(hdr[32..36].try_into().unwrap());
        let format = match hdr[36] {
            0 => BufferFormat::Argb8888,
            1 => BufferFormat::Xrgb8888,
            other => bail!("Invalid VideoFrame BufferFormat tag: {other}."),
        };
        let codec = VideoCodec::try_from(hdr[37]).with_context(loc!(), || {
            format!("Unsupported VideoCodec tag: {}.", hdr[37])
        })?;
        let color_space = VideoColorSpace::try_from(hdr[38]).with_context(loc!(), || {
            format!("Unsupported VideoColorSpace tag: {}.", hdr[38])
        })?;
        let flags = hdr[39];
        if (flags & !VIDEO_FRAME_FLAG_KEYFRAME) != 0 {
            bail!("Invalid VideoFrame flags byte: 0x{flags:02x}.");
        }
        let is_keyframe = (flags & VIDEO_FRAME_FLAG_KEYFRAME) != 0;
        let encoded_width = u32::from_be_bytes(hdr[40..44].try_into().unwrap());
        let encoded_height = u32::from_be_bytes(hdr[44..48].try_into().unwrap());
        let payload_len = u32::from_be_bytes(hdr[48..52].try_into().unwrap()) as usize;

        let metadata = BufferMetadata {
            width,
            height,
            stride,
            format,
        };
        Self::validate_dimensions(&metadata, encoded_width, encoded_height, payload_len)
            .location(loc!())?;

        let mut payload = vec![0u8; payload_len];
        stream.read_exact(&mut payload).location(loc!())?;

        Ok(Self {
            frame_seq,
            client,
            surface,
            metadata,
            codec,
            color_space,
            encoded_width,
            encoded_height,
            is_keyframe,
            payload,
        })
    }
}

/// Asynchronous handle for an off-main-thread encoded [`VideoFrame`], mirroring
/// [`StreamingCompressedTiles`] so `write_loop` preserves strict `Normal`-lane
/// commit ordering while allowing `High`-priority objects to preempt during
/// encoding.
pub struct PendingVideoFrame {
    pub uncompressed_size: usize,
    pub frame: Receiver<Option<VideoFrame>>,
}

#[cfg(test)]
#[path = "framing_tests.rs"]
mod tests;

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

//! Pure-Rust wire types, validation bounds, and binary framing for `speshka`
//! tiled pixel frames.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::collections::BinaryHeap;
use std::fmt;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::num::NonZeroU8;
use std::str::FromStr;

use bytes::Buf;
use bytes::BufMut;
#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::Receiver;
#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::TryRecvError;
use enum_as_inner::EnumAsInner;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;
use static_assertions::const_assert;
use static_assertions::const_assert_eq;

#[cfg(target_arch = "wasm32")]
use crate::channel::Receiver;
#[cfg(target_arch = "wasm32")]
use crate::channel::TryRecvError;
use crate::filtering::scroll::FrameHints;
use crate::prelude::*;

const_assert!(mem::size_of::<usize>() >= mem::size_of::<u32>());

/// Pixel format for 32-bit little-endian BGRA / BGRX framebuffers.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, EnumAsInner, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum BufferFormat {
    Argb8888 = 0,
    Xrgb8888 = 1,
}

impl BufferFormat {
    /// Returns `true` when byte 3 carries a meaningful alpha channel.
    #[inline]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::Argb8888)
    }
}

/// Dimensions, row stride (in bytes), and pixel format of a 2D framebuffer.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct BufferMetadata {
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub format: BufferFormat,
}

impl BufferMetadata {
    /// Validates positive dimensions, 4-byte-aligned stride `>= width * 4`, and
    /// a single buffer's signed 32-bit `wl_shm` byte size (leaving 63 bytes of
    /// headroom so rounding that single buffer up to 64-byte slot alignment fits
    /// in `i32`; does not bound the shared `SlotPool` across multiple buffers),
    /// returning total buffer pixels (`height * stride / 4`).
    pub fn validate(&self) -> Result<usize> {
        const MAX_SHM_BUFFER_BYTES: i32 = i32::MAX - 63;

        if self.width <= 0 || self.height <= 0 {
            bail!("invalid buffer dimensions: {}x{}", self.width, self.height);
        }
        if self.stride % 4 != 0 {
            bail!("buffer stride {} is not a multiple of 4", self.stride);
        }
        let min_stride = self
            .width
            .checked_mul(4)
            .context(loc!(), "buffer width * 4 overflow")?;
        if self.stride < min_stride {
            bail!("buffer stride {} < width * 4 ({min_stride})", self.stride);
        }
        let byte_len = self
            .height
            .checked_mul(self.stride)
            .filter(|&len| len <= MAX_SHM_BUFFER_BYTES)
            .with_context(loc!(), || {
                format!(
                    "buffer byte size ({} * {}) exceeds wl_shm limit ({MAX_SHM_BUFFER_BYTES})",
                    self.height, self.stride
                )
            })? as usize;
        Ok(byte_len / 4)
    }
}

/// Signed 2D damage rectangle in buffer-pixel coordinates (`(x, y)` origin,
/// `(w, h)` size).
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Hash)]
pub struct DamageRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl DamageRect {
    #[inline]
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }
}

/// Frame dimensions, stride, and pixel format for the standalone `Encoder` API.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct FrameSpec {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: BufferFormat,
}

impl FrameSpec {
    /// Creates a tightly packed (`stride == width * 4`) [`FrameSpec`].
    pub fn tight(width: u32, height: u32, format: BufferFormat) -> Result<Self> {
        let stride = width
            .checked_mul(4)
            .context(loc!(), "FrameSpec width * 4 overflow")?;
        Self::new(width, height, stride, format)
    }

    /// Creates and validates a [`FrameSpec`] with an explicit row stride in bytes.
    pub fn new(width: u32, height: u32, stride: u32, format: BufferFormat) -> Result<Self> {
        let spec = Self {
            width,
            height,
            stride,
            format,
        };
        spec.metadata().location(loc!())?;
        Ok(spec)
    }

    /// Converts this spec into a validated [`BufferMetadata`].
    pub fn metadata(&self) -> Result<BufferMetadata> {
        let width = i32::try_from(self.width).context(loc!(), "FrameSpec width exceeds i32")?;
        let height = i32::try_from(self.height).context(loc!(), "FrameSpec height exceeds i32")?;
        let stride = i32::try_from(self.stride).context(loc!(), "FrameSpec stride exceeds i32")?;
        let metadata = BufferMetadata {
            width,
            height,
            stride,
            format: self.format,
        };
        metadata.validate().location(loc!())?;
        Ok(metadata)
    }

    /// Returns the required minimum pixel slice length in bytes (`height * stride`).
    pub fn byte_len(&self) -> Result<usize> {
        let pixels = self
            .metadata()
            .location(loc!())?
            .validate()
            .location(loc!())?;
        pixels
            .checked_mul(4)
            .context(loc!(), "FrameSpec byte_len overflow")
    }
}

/// Per-frame options for standalone `Encoder` calls.
#[derive(Debug, Copy, Clone)]
pub struct EncodeOptions<'a> {
    pub mode: CompressionMode,
    pub damage: Option<&'a [DamageRect]>,
    pub frame_seq: u64,
    pub client: u64,
    pub surface: u64,
    pub hints: Option<&'a FrameHints>,
}

impl Default for EncodeOptions<'_> {
    fn default() -> Self {
        Self {
            mode: CompressionMode::Lossless,
            damage: None,
            frame_seq: 0,
            client: 0,
            surface: 0,
            hints: None,
        }
    }
}

impl<'a> EncodeOptions<'a> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            mode: CompressionMode::Lossless,
            damage: None,
            frame_seq: 0,
            client: 0,
            surface: 0,
            hints: None,
        }
    }

    #[inline]
    pub const fn with_mode(mut self, mode: CompressionMode) -> Self {
        self.mode = mode;
        self
    }

    #[inline]
    pub const fn with_damage(mut self, damage: &'a [DamageRect]) -> Self {
        self.damage = Some(damage);
        self
    }

    #[inline]
    pub const fn with_frame_seq(mut self, frame_seq: u64) -> Self {
        self.frame_seq = frame_seq;
        self
    }

    #[inline]
    pub const fn with_stream_ids(mut self, client: u64, surface: u64) -> Self {
        self.client = client;
        self.surface = surface;
        self
    }

    #[inline]
    pub const fn with_hints(mut self, hints: &'a FrameHints) -> Self {
        self.hints = Some(hints);
        self
    }
}

/// Outcome returned by standalone `Decoder` frame decode methods.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct DecodeResult {
    pub header: RawBufferHeader,
    pub tiles_decoded: usize,
    pub copy_rects_applied: usize,
}

/// Minimum allowed JPEG quality for [`CompressionMode::Hybrid`].
pub const MIN_JPEG_QUALITY: u8 = 1;

/// Maximum allowed JPEG quality for [`CompressionMode::Hybrid`].
pub const MAX_JPEG_QUALITY: u8 = 100;

/// Default JPEG quality for [`CompressionMode::Hybrid`] (`Q91` paired with
/// static `0.59` AC zero-bias matches `Q90` wire bytes at higher PSNR/SSIM).
pub const DEFAULT_JPEG_QUALITY: u8 = 91;

/// Validated JPEG quality (`1..=100`, default `91`).
///
/// Wraps [`NonZeroU8`] so [`Option<JpegQuality>`] is 1 byte and serializes as a
/// plain `u8` in `RawBuffer` frames.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct JpegQuality(NonZeroU8);

const_assert_eq!(mem::size_of::<JpegQuality>(), 1);
const_assert_eq!(mem::size_of::<Option<JpegQuality>>(), 1);

impl JpegQuality {
    pub const MIN: Self = Self(NonZeroU8::new(MIN_JPEG_QUALITY).unwrap());
    pub const MAX: Self = Self(NonZeroU8::new(MAX_JPEG_QUALITY).unwrap());
    pub const DEFAULT: Self = Self(NonZeroU8::new(DEFAULT_JPEG_QUALITY).unwrap());

    #[inline]
    pub const fn new_checked(value: u8) -> Option<Self> {
        if value >= MIN_JPEG_QUALITY && value <= MAX_JPEG_QUALITY {
            match NonZeroU8::new(value) {
                Some(nz) => Some(Self(nz)),
                None => None,
            }
        } else {
            None
        }
    }

    #[inline]
    pub fn new(value: u8) -> Result<Self> {
        Self::new_checked(value).with_context(loc!(), || {
            format!(
                "invalid JPEG quality {value}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
            )
        })
    }

    #[inline]
    pub const fn get(self) -> u8 {
        self.0.get()
    }

    #[inline]
    pub const fn into_non_zero(self) -> NonZeroU8 {
        self.0
    }
}

impl Default for JpegQuality {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u8> for JpegQuality {
    type Error = anyhow::Error;

    #[inline]
    fn try_from(value: u8) -> Result<Self> {
        Self::new(value)
    }
}

impl From<JpegQuality> for u8 {
    #[inline]
    fn from(quality: JpegQuality) -> Self {
        quality.get()
    }
}

impl fmt::Display for JpegQuality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for JpegQuality {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let value = u8::from_str(s).with_context(loc!(), || {
            format!(
                "invalid JPEG quality {s:?}: expected integer {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
            )
        })?;
        Self::new(value)
    }
}

/// Chroma subsampling mode for lossy TurboJPEG tiles in hybrid compression.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub enum JpegSubsamp {
    #[default]
    Sub444,
    Sub422,
    Sub420,
}

#[cfg(test)]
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

/// Frame compression mode: lossless, opt-in hybrid `TextSafe` TurboJPEG, or
/// opt-in full-video mode (with lossless `speshka` fallback for non-video
/// surfaces).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum CompressionMode {
    #[default]
    Lossless,
    Hybrid {
        quality: JpegQuality,
        subsamp: JpegSubsamp,
    },
    Video,
}

impl CompressionMode {
    pub const fn hybrid_default() -> Self {
        Self::Hybrid {
            quality: JpegQuality::DEFAULT,
            subsamp: JpegSubsamp::Sub444,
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

/// Hard upper bound on client-local raw L1 tile cache budget in bytes (`4 GiB`
/// on 64-bit targets, `1 GiB` on 32-bit targets).
pub const MAX_TILE_CACHE_L1_BYTES: usize = if usize::BITS >= 64 {
    (MAX_TILE_CACHE_L1_MIB as usize).saturating_mul(1024 * 1024)
} else {
    1024 * 1024 * 1024
};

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
/// echoed on in-band [`RawBufferHeader::reset_tile_cache`] resets.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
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

    pub const WIRE_LEN: usize = 8;

    pub fn put_to(self, buf: &mut &mut [u8]) {
        buf.put_u32(self.l2_budget_bytes);
        buf.put_u32(self.max_slots);
    }

    pub fn get_from(buf: &mut &[u8]) -> Result<Self> {
        let cfg = Self {
            l2_budget_bytes: buf.get_u32(),
            max_slots: buf.get_u32(),
        };
        cfg.validate().location(loc!())?;
        Ok(cfg)
    }
}

impl Default for TileCacheConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Which region of a cached tile slot a [`TilePayload::CacheHit`] copies.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, IntoPrimitive, TryFromPrimitive)]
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

#[inline]
pub fn decode_tag<T: TryFrom<u8>>(raw: u8, label: &str) -> Result<T> {
    T::try_from(raw).map_err(|_| anyhow!("invalid {label} tag: {raw}"))
}

#[inline]
fn validate_cache_slot_id(slot_id: u32) -> Result<()> {
    if slot_id as usize >= MAX_WIRE_TILE_CACHE_SLOTS {
        bail!("tile cache slot_id {slot_id} out of range (max {MAX_WIRE_TILE_CACHE_SLOTS})");
    }
    Ok(())
}

/// Admission metadata carried by a `CachePut` [`CompressedTile`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct CachePut {
    pub slot_id: u32,
    /// When `true`, S3-FIFO admits this tile directly into `Main` (ghost hit on
    /// encoder); otherwise into `Small`.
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
        validate_cache_slot_id(self.slot_id).location(loc!())?;
        Ok(self.slot_id | (u32::from(u8::from(self.region)) << CACHE_REGION_SHIFT))
    }

    #[inline]
    pub fn from_u24(raw: u32) -> Result<Self> {
        if raw > 0x00FF_FFFF {
            bail!("CacheHitRef raw value {raw:#010x} exceeds 24 bits");
        }
        let region_bits = (raw >> CACHE_REGION_SHIFT) as u8;
        let region = decode_tag(region_bits, "CacheHitRegion")?;
        let slot_id = raw & CACHE_SLOT_MASK;
        validate_cache_slot_id(slot_id).location(loc!())?;
        Ok(Self { slot_id, region })
    }

    /// Validates that `self` is compatible with destination tile `rect`.
    #[inline]
    pub fn validate_for_rect(self, rect: TileRect) -> Result<()> {
        validate_cache_slot_id(self.slot_id).location(loc!())?;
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

/// Maximum active band height (rows) encoded in column-major skip-column
/// (`_SC`) order in [`LeafPayload::BandRepRow`]; taller bands fall back to
/// row-major `SubGreen(BGR)` (or 1-level `x_split` in dict mode).
pub(crate) const BAND_REPROW_BIGROW_MAX_H: usize = 48;

/// Minimum active band height (rows) eligible for uniform bottom-padding in
/// [`LeafPayload::BandRepRow`].
pub(crate) const BAND_REPROW_PAD_MIN_H: usize = 3;

/// Maximum active band height (rows) eligible for stateless `PAD_TOP_MAX24`
/// uniform bottom-padding in [`LeafPayload::BandRepRow`].
pub(crate) const BAND_REPROW_PAD_MAX_H: usize = 24;

/// Maximum dict-scoped uniform column-pad target height (`dict_pad_h`) carried
/// by [`BandDictMeta`].
pub const MAX_BAND_DICT_PAD_H: u8 = 48;

/// Minimum width (pixels) of each half when splitting a dict-mode `BigRow`
/// (`h > 48`) vertically at `sx`.
pub const BAND_REPROW_X_SPLIT_MIN_SIDE: usize = 32;

/// Maximum uncompressed session band dictionary payload size in bytes
/// (`256 KiB` content plus up to `8 KiB` finalized Zstd dictionary header).
pub const MAX_BAND_DICT_RAW_BYTES: usize = 264 * 1024;

/// Maximum number of [`BandDictOp`] items carried in a single
/// [`RawBufferHeader`].
pub const MAX_HEADER_BAND_DICT_OPS: usize = 32;

/// Hard upper bound on simultaneously live (active plus retired-but-L2-pinned)
/// session band dictionaries tracked per connection.
pub const MAX_CLIENT_LIVE_BAND_DICTS: usize = 32;

const_assert!(MAX_BAND_DICT_PAD_H as usize <= BAND_REPROW_BIGROW_MAX_H);

/// Immutable per-dictionary parameters carried by [`BandDictOp::Define`] and
/// shared by encoder and decoder for every dict-backed [`LeafPayload::BandRepRow`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct BandDictMeta {
    /// Dominant background `BGR` color subtracted from template rows, active
    /// skip-column runs, and unsplit `BigRow` bands.
    pub dict_bg: [u8; 3],
    /// Uniform column-pad target height (`0` disables uniform padding;
    /// otherwise `BAND_REPROW_PAD_MIN_H..=MAX_BAND_DICT_PAD_H`).
    pub dict_pad_h: u8,
}

impl BandDictMeta {
    pub fn validate(self) -> Result<()> {
        if self.dict_pad_h != 0
            && !(BAND_REPROW_PAD_MIN_H as u8..=MAX_BAND_DICT_PAD_H).contains(&self.dict_pad_h)
        {
            bail!(
                "Invalid BandDictMeta dict_pad_h {}: expected 0 or {BAND_REPROW_PAD_MIN_H}..={MAX_BAND_DICT_PAD_H}.",
                self.dict_pad_h
            );
        }
        Ok(())
    }
}

/// Dictionary payload encoding carried by [`BandDictOp::Define`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum BandDictKind {
    /// Raw content dictionary (`ZSTD_dct_rawContent`).
    RawContent = 0,
    /// Finalized Zstd dictionary (`ZDICT_finalizeDictionary` / `ZSTD_dct_fullDict`).
    FullDict = 1,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
enum BandDictOpTag {
    DefineRaw = 0,
    DefineFull = 1,
    Retire = 2,
}

/// In-band session band-dictionary lifecycle operation carried on
/// [`RawBufferHeader`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum BandDictOp {
    Define {
        dict_id: u32,
        kind: BandDictKind,
        meta: BandDictMeta,
        data: EncodedBytes,
    },
    Retire {
        dict_id: u32,
    },
}

impl BandDictOp {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Define {
                dict_id,
                meta,
                data,
                ..
            } => {
                if *dict_id == 0 {
                    bail!("Invalid BandDictOp::Define dict_id 0 (reserved for stateless mode).");
                }
                meta.validate().location(loc!())?;
                data.validate_range(1, MAX_BAND_DICT_RAW_BYTES)
                    .location(loc!())
            },
            Self::Retire { dict_id } => {
                if *dict_id == 0 {
                    bail!("Invalid BandDictOp::Retire dict_id 0.");
                }
                Ok(())
            },
        }
    }

    /// Exact serialized wire byte length of this operation inside
    /// [`RawBufferHeader`].
    #[inline]
    pub const fn wire_len(&self) -> u64 {
        match self {
            Self::Define { data, .. } => 1 + 4 + 3 + 1 + 1 + 4 + data.len() as u64,
            Self::Retire { .. } => 1 + 4,
        }
    }

    pub fn write_framed<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.validate().location(loc!())?;
        match self {
            Self::Define {
                dict_id,
                kind,
                meta,
                data,
            } => {
                let tag = match kind {
                    BandDictKind::RawContent => BandDictOpTag::DefineRaw,
                    BandDictKind::FullDict => BandDictOpTag::DefineFull,
                };
                write_fixed::<9, _>(stream, |cur| {
                    cur.put_u8(tag.into());
                    cur.put_u32(*dict_id);
                    cur.put_slice(&meta.dict_bg);
                    cur.put_u8(meta.dict_pad_h);
                })
                .location(loc!())?;
                data.write_framed_range(1, MAX_BAND_DICT_RAW_BYTES, stream)
                    .location(loc!())
            },
            Self::Retire { dict_id } => write_fixed::<5, _>(stream, |cur| {
                cur.put_u8(BandDictOpTag::Retire.into());
                cur.put_u32(*dict_id);
            })
            .location(loc!()),
        }
    }

    pub fn read_framed<R: Read>(stream: &mut R) -> Result<Self> {
        let tag: BandDictOpTag = read_tag(stream, "BandDictOp").location(loc!())?;
        match tag {
            BandDictOpTag::DefineRaw | BandDictOpTag::DefineFull => {
                let (dict_id, meta) = read_fixed::<8, _, _>(stream, |cur| {
                    let dict_id = cur.get_u32();
                    let dict_bg = [cur.get_u8(), cur.get_u8(), cur.get_u8()];
                    let dict_pad_h = cur.get_u8();
                    Ok((
                        dict_id,
                        BandDictMeta {
                            dict_bg,
                            dict_pad_h,
                        },
                    ))
                })
                .location(loc!())?;
                if dict_id == 0 {
                    bail!("Invalid BandDictOp::Define dict_id 0 (reserved for stateless mode).");
                }
                meta.validate().location(loc!())?;
                let data = EncodedBytes::read_framed_range(1, MAX_BAND_DICT_RAW_BYTES, stream)
                    .location(loc!())?;
                let kind = match tag {
                    BandDictOpTag::DefineRaw => BandDictKind::RawContent,
                    BandDictOpTag::DefineFull => BandDictKind::FullDict,
                    BandDictOpTag::Retire => unreachable!(),
                };
                Ok(Self::Define {
                    dict_id,
                    kind,
                    meta,
                    data,
                })
            },
            BandDictOpTag::Retire => {
                let dict_id = u32::framed_read(stream).location(loc!())?;
                if dict_id == 0 {
                    bail!("Invalid BandDictOp::Retire dict_id 0.");
                }
                Ok(Self::Retire { dict_id })
            },
        }
    }
}

/// Maximum number of active bands possible in a tile of height `<= TILE_H`
/// (adjacent bands are separated by at least 2 gap rows: 1 template + 1 repeat).
pub(crate) const MAX_BAND_REPROW_BANDS: usize = TILE_H.div_ceil(3);

/// Active row band extracted from a [`LeafPayload::BandRepRow`] `is_rep` bitmask.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct BandRepRowBand {
    pub(crate) y0: u16,
    pub(crate) h: u16,
    pub(crate) pad_h: u16,
}

/// Bitmask-native row classification and band layout for
/// [`LeafPayload::BandRepRow`] (`th <= TILE_H`), shared identically by wire
/// validation, encoder, and decoder.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct BandRepRowPlan {
    pub(crate) rep_words: [u64; 4],
    pub(crate) tmpl_words: [u64; 4],
    bands: [BandRepRowBand; MAX_BAND_REPROW_BANDS],
    n_bands: usize,
    pub(crate) n_tmpl: usize,
    pub(crate) n_small: usize,
    pub(crate) big_rows: usize,
    pub(crate) needs_fallback_bg: bool,
    pub(crate) min_stream_len: usize,
    pub(crate) max_stream_len: usize,
}

#[inline]
const fn valid_row_word_mask(word_idx: usize, th: usize) -> u64 {
    let base = word_idx * 64;
    if base >= th {
        0
    } else if th - base >= 64 {
        u64::MAX
    } else {
        (1u64 << (th - base)) - 1
    }
}

#[inline]
const fn dict_bigrow_stream_bounds(tw: usize, bh: usize, pad_cap: usize) -> (usize, usize) {
    let unsplit_len = 1 + bh * tw * 3;
    if tw < BAND_REPROW_X_SPLIT_MIN_SIDE * 2 {
        return (unsplit_len, unsplit_len);
    }
    // A split `BigRow` (`bh > 48`) emits 1-byte `sx` + 2 `sub_is_rep` bitmasks
    // and at least one template row per half (`tw * 3` bytes total).
    let min_len = 1 + 2 * bh.div_ceil(8) + tw * 3;
    let max_bands = bh.div_ceil(3);
    let max_masks = max_bands * (tw.div_ceil(8) + 1);
    let max_extra_pad_rows = ((bh + 2) / 5) * pad_cap.saturating_sub(BAND_REPROW_PAD_MIN_H);
    let max_len = 1 + 2 * bh.div_ceil(8) + max_masks + (bh + max_extra_pad_rows) * tw * 3;
    (min_len, max_len)
}

impl BandRepRowPlan {
    fn from_rep_words_inner(
        tw: usize,
        th: usize,
        rep_words: [u64; 4],
        dict_pad_override: Option<u8>,
        dict_wire_bounds: bool,
        allow_bigrow_x_split: bool,
    ) -> Self {
        assert!(tw >= 1 && (1..=TILE_H).contains(&th) && tw * th <= TILE_PIXELS);
        assert!((rep_words[0] & 1) == 0);

        let mut tmpl_words = [0u64; 4];
        let mut bands = [BandRepRowBand::default(); MAX_BAND_REPROW_BANDS];
        let mut n_bands = 0usize;
        let mut n_tmpl = 0usize;

        for w_idx in 0..4 {
            let valid = valid_row_word_mask(w_idx, th);
            let rep = rep_words[w_idx];
            assert!((rep & !valid) == 0);
            let next_bit0 = if w_idx + 1 < 4 {
                rep_words[w_idx + 1] & 1
            } else {
                0
            };
            let rep_next = (rep >> 1) | (next_bit0 << 63);
            let tmpl = (!rep) & rep_next & valid;
            tmpl_words[w_idx] = tmpl;
            n_tmpl += tmpl.count_ones() as usize;

            // Extract every contiguous 1-run in `active = !(rep | rep_next) & valid`
            // via rightmost-1-run carry-clear (`x + (x & -x)`), merging runs that
            // span a 64-bit word boundary.
            let base = (w_idx * 64) as u16;
            let mut active = !(rep | rep_next) & valid;
            while active != 0 {
                let start = active.trailing_zeros() as u16;
                let lsb = active.isolate_lowest_one();
                let carried = active.wrapping_add(lsb);
                let end = if carried == 0 {
                    64u16
                } else {
                    carried.trailing_zeros() as u16
                };
                active &= carried;
                let y0 = base + start;
                let h = end - start;
                if start == 0 && n_bands > 0 && bands[n_bands - 1].y0 + bands[n_bands - 1].h == y0 {
                    bands[n_bands - 1].h += h;
                    bands[n_bands - 1].pad_h += h;
                } else {
                    bands[n_bands] = BandRepRowBand { y0, h, pad_h: h };
                    n_bands += 1;
                }
            }
        }

        let pad_target: u16 = if let Some(dict_pad_h) = dict_pad_override {
            u16::from(dict_pad_h)
        } else {
            // Stateless `PAD_TOP_MAX24`: align uniform text-line bands
            // (`3..=24` rows) to the tile's tallest band in `3..=24` rows.
            let mut target = 0u16;
            for b in &bands[..n_bands] {
                if (BAND_REPROW_PAD_MIN_H as u16..=BAND_REPROW_PAD_MAX_H as u16).contains(&b.h)
                    && b.h > target
                {
                    target = b.h;
                }
            }
            target
        };
        if pad_target >= BAND_REPROW_PAD_MIN_H as u16 {
            for b in &mut bands[..n_bands] {
                if b.h >= BAND_REPROW_PAD_MIN_H as u16 && b.h < pad_target {
                    b.pad_h = pad_target;
                }
            }
        }

        let mask_bytes = tw.div_ceil(8);
        let mut n_small = 0usize;
        let mut big_rows = 0usize;
        let mut min_stream_len = n_tmpl * tw * 3;
        let mut max_stream_len = min_stream_len;
        let bigrow_pad_cap = if dict_wire_bounds {
            usize::from(MAX_BAND_DICT_PAD_H)
        } else {
            usize::from(pad_target)
        };
        for b in &bands[..n_bands] {
            if b.h as usize > BAND_REPROW_BIGROW_MAX_H {
                let bh = b.h as usize;
                big_rows += bh;
                if allow_bigrow_x_split {
                    let (b_min, b_max) = dict_bigrow_stream_bounds(tw, bh, bigrow_pad_cap);
                    min_stream_len += b_min;
                    max_stream_len += b_max;
                } else {
                    let raw = bh * tw * 3;
                    min_stream_len += raw;
                    max_stream_len += raw;
                }
            } else {
                n_small += 1;
                min_stream_len += mask_bytes;
                let max_pad_h = if dict_wire_bounds && b.h >= BAND_REPROW_PAD_MIN_H as u16 {
                    usize::from(MAX_BAND_DICT_PAD_H)
                } else {
                    b.pad_h as usize
                };
                max_stream_len += mask_bytes + max_pad_h * tw * 3;
            }
        }

        let needs_fallback_bg = dict_pad_override.is_none()
            && !dict_wire_bounds
            && n_bands == 1
            && bands[0].y0 == 0
            && bands[0].h as usize == th
            && th <= BAND_REPROW_BIGROW_MAX_H;

        Self {
            rep_words,
            tmpl_words,
            bands,
            n_bands,
            n_tmpl,
            n_small,
            big_rows,
            needs_fallback_bg,
            min_stream_len,
            max_stream_len,
        }
    }

    /// Builds a validated stateless (`PAD_TOP_MAX24`) band plan directly from
    /// `[u64; 4]` row-repeat words.
    ///
    /// Caller must ensure `1 <= th <= TILE_H`, `tw >= 1`, `tw * th <= TILE_PIXELS`,
    /// bit 0 of `rep_words[0]` is `0`, and all bits `>= th` are `0`.
    pub(crate) fn from_rep_words(tw: usize, th: usize, rep_words: [u64; 4]) -> Self {
        Self::from_rep_words_inner(tw, th, rep_words, None, false, false)
    }

    /// Builds a validated dict-mode (`dict_pad_h`) band plan directly from
    /// `[u64; 4]` row-repeat words.
    pub(crate) fn from_rep_words_dict(
        tw: usize,
        th: usize,
        rep_words: [u64; 4],
        dict_pad_h: u8,
        allow_bigrow_x_split: bool,
    ) -> Self {
        assert!(dict_pad_h <= MAX_BAND_DICT_PAD_H);
        Self::from_rep_words_inner(
            tw,
            th,
            rep_words,
            Some(dict_pad_h),
            false,
            allow_bigrow_x_split,
        )
    }

    fn parse_rep_words(tw: usize, th: usize, is_rep: &[u8]) -> Result<[u64; 4]> {
        if tw == 0 || th == 0 || th > TILE_H || tw.saturating_mul(th) > TILE_PIXELS {
            bail!("invalid BandRepRow tile dimensions {tw}x{th}");
        }
        let expected_len = th.div_ceil(8);
        validate_exact_len(is_rep.len(), expected_len, "BandRepRow is_rep")?;
        if (is_rep[0] & 1) != 0 {
            bail!("invalid BandRepRow is_rep: bit 0 must be 0");
        }
        let rem_bits = th & 7;
        if rem_bits != 0 && (is_rep[expected_len - 1] >> rem_bits) != 0 {
            bail!("non-zero padding bits in BandRepRow is_rep");
        }
        let mut raw = [0u8; 32];
        raw[..expected_len].copy_from_slice(is_rep);
        Ok([
            u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            u64::from_le_bytes(raw[24..32].try_into().unwrap()),
        ])
    }

    /// Validates wire `is_rep` bytes for a stateless `tw x th` tile and
    /// constructs its [`BandRepRowPlan`].
    pub(crate) fn from_wire_bytes(tw: usize, th: usize, is_rep: &[u8]) -> Result<Self> {
        let rep_words = Self::parse_rep_words(tw, th, is_rep)?;
        Ok(Self::from_rep_words(tw, th, rep_words))
    }

    /// Validates wire `is_rep` bytes for a dict-backed `tw x th` tile using
    /// framing-layer upper bounds (`dict_pad_h <= MAX_BAND_DICT_PAD_H`,
    /// 1-level `BigRow` `x_split` enabled).
    pub(crate) fn from_wire_bytes_dict_bounds(tw: usize, th: usize, is_rep: &[u8]) -> Result<Self> {
        let rep_words = Self::parse_rep_words(tw, th, is_rep)?;
        Ok(Self::from_rep_words_inner(
            tw,
            th,
            rep_words,
            Some(MAX_BAND_DICT_PAD_H),
            true,
            true,
        ))
    }

    /// Validates wire `is_rep` bytes for a dict-backed tile or split `BigRow`
    /// half with a concrete `dict_pad_h`.
    pub(crate) fn from_wire_bytes_dict(
        tw: usize,
        th: usize,
        is_rep: &[u8],
        dict_pad_h: u8,
        allow_bigrow_x_split: bool,
    ) -> Result<Self> {
        let rep_words = Self::parse_rep_words(tw, th, is_rep)?;
        Ok(Self::from_rep_words_dict(
            tw,
            th,
            rep_words,
            dict_pad_h,
            allow_bigrow_x_split,
        ))
    }

    /// Serializes raw `[u64; 4]` row-repeat words into the exact
    /// `th.div_ceil(8)`-byte wire representation.
    #[inline]
    pub(crate) fn encode_is_rep_words(rep_words: [u64; 4], th: usize) -> Vec<u8> {
        let n_bytes = th.div_ceil(8);
        let mut raw = [0u8; 32];
        raw[0..8].copy_from_slice(&rep_words[0].to_le_bytes());
        raw[8..16].copy_from_slice(&rep_words[1].to_le_bytes());
        raw[16..24].copy_from_slice(&rep_words[2].to_le_bytes());
        raw[24..32].copy_from_slice(&rep_words[3].to_le_bytes());
        raw[..n_bytes].to_vec()
    }

    /// Serializes `self.rep_words` into the exact `th.div_ceil(8)`-byte wire
    /// representation.
    #[inline]
    pub(crate) fn to_is_rep_bytes(&self, th: usize) -> Vec<u8> {
        Self::encode_is_rep_words(self.rep_words, th)
    }

    #[inline]
    pub(crate) fn bands(&self) -> &[BandRepRowBand] {
        &self.bands[..self.n_bands]
    }
}

#[inline]
pub fn write_fixed<const N: usize, W: Write>(
    stream: &mut W,
    encode: impl FnOnce(&mut &mut [u8]),
) -> Result<()> {
    let mut buf = [0u8; N];
    let mut cur = buf.as_mut_slice();
    encode(&mut cur);
    assert_eq!(cur.remaining_mut(), 0, "fixed {N}-byte write underflowed");
    stream.write_all(&buf).location(loc!())
}

#[inline]
pub fn read_fixed<const N: usize, R: Read, T>(
    stream: &mut R,
    decode: impl FnOnce(&mut &[u8]) -> Result<T>,
) -> Result<T> {
    let mut buf = [0u8; N];
    stream.read_exact(&mut buf).location(loc!())?;
    let mut cur = buf.as_slice();
    let val = decode(&mut cur)?;
    assert_eq!(
        cur.remaining(),
        0,
        "fixed {N}-byte read left trailing bytes"
    );
    Ok(val)
}

#[inline]
fn read_u24<R: Read>(stream: &mut R) -> Result<u32> {
    read_fixed::<3, _, _>(stream, |cur| Ok(cur.get_uint(3) as u32))
}

/// Returns the exact bitpacked index byte length for `n_pixels` pixels indexed
/// into an `n_colors`-entry palette (`1`/`2`/`4`/`8` bpp for `2`/`3..=4`/
/// `5..=16`/`17..=256` colors).
#[inline]
pub fn packed_palette_indices_len(n_pixels: usize, n_colors: usize) -> usize {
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
        stream.write_all(&[*self]).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        read_fixed::<1, _, _>(stream, |cur| Ok(cur.get_u8()))
    }
}

impl Framed for bool {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u8::from(*self).framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        Ok(u8::framed_read(stream).location(loc!())? != 0)
    }
}

#[inline]
fn read_tag<T: TryFrom<u8>, R: Read>(stream: &mut R, label: &str) -> Result<T> {
    decode_tag(u8::framed_read(stream).location(loc!())?, label)
}

impl Framed for u32 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        stream.write_all(&self.to_be_bytes()).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        read_fixed::<4, _, _>(stream, |cur| Ok(cur.get_u32()))
    }
}

impl Framed for u64 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        stream.write_all(&self.to_be_bytes()).location(loc!())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        read_fixed::<8, _, _>(stream, |cur| Ok(cur.get_u64()))
    }
}

impl Framed for usize {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u32::try_from(*self)
            .context(loc!(), "framed usize exceeds u32::MAX")?
            .framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        u32::framed_read(stream).map(|u| u as Self)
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
fn read_exact_vec<R: Read>(stream: &mut R, len: usize) -> Result<Vec<u8>> {
    read_exact_vec_with_cap(stream, len, len)
}

/// Reads an exact known `len` bytes from `stream`, capping initial capacity so
/// truncated streams with large length headers cannot trigger oversized
/// pre-allocations.
pub fn read_exact_vec_capped<R: Read>(stream: &mut R, len: usize) -> Result<Vec<u8>> {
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

/// Reads a `u32`-length-prefixed byte vector whose length must equal
/// `expected_len` before allocating.
fn read_exact_len_vec<R: Read>(
    stream: &mut R,
    expected_len: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let len = u32::framed_read(stream).location(loc!())? as usize;
    if len != expected_len {
        bail!("{label} len {len} != expected {expected_len}");
    }
    read_exact_vec(stream, len)
}

/// Hard upper bound on uncompressed framed object and byte-vector payload size
/// (12 MiB; covers the largest valid `MessageType::Object`, an 8 MiB
/// `ToplevelIcon`, while preventing 64 MiB zstd/rkyv heap amplification).
pub const MAX_OBJECT_UNCOMPRESSED_BYTES: usize = 12 * 1024 * 1024;

const_assert!(MAX_OBJECT_UNCOMPRESSED_BYTES <= u32::MAX as usize);

impl Framed for Vec<u8> {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        if self.len() > MAX_OBJECT_UNCOMPRESSED_BYTES {
            bail!(
                "Framed byte vector length {} exceeds MAX_OBJECT_UNCOMPRESSED_BYTES ({MAX_OBJECT_UNCOMPRESSED_BYTES}).",
                self.len()
            );
        }
        self.len().framed_write(stream).location(loc!())?;
        stream.write_all(self).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let len = u32::framed_read(stream).location(loc!())? as usize;
        if len > MAX_OBJECT_UNCOMPRESSED_BYTES {
            bail!(
                "Framed byte vector length {len} exceeds MAX_OBJECT_UNCOMPRESSED_BYTES ({MAX_OBJECT_UNCOMPRESSED_BYTES})."
            );
        }
        read_exact_vec_capped(stream, len)
    }
}

/// Wire compression tag shared by framed objects and [`EncodedBytes`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum CompressionTag {
    Uncompressed = 0,
    Zstd = 1,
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

/// Maximum buffer width or height (pixels) encoded with compact 8-byte
/// `u16` `(x, y, w - 1, h - 1)` [`TileRect`] entries in [`RawBufferHeader`].
pub const COMPACT_TILE_RECT_MAX_DIM: u32 = u16::MAX as u32 + 1;

const TILE_RECT_COMPACT_LEN: usize = 8;
const TILE_RECT_WIDE_LEN: usize = 16;
/// Serialized byte length of a compact relative sub-tile [`TileRect`] entry
/// (`dx`, `dy`, `w - 1`, `h - 1` as 4 `u8`s).
pub const SUBTILE_RECT_WIRE_LEN: usize = 4;

impl TileRect {
    /// Returns `true` when every in-bounds non-empty `TileRect` in a
    /// `width x height` frame fits in the compact 8-byte `u16` encoding.
    #[inline]
    pub const fn uses_compact_wire(width: u32, height: u32) -> bool {
        width <= COMPACT_TILE_RECT_MAX_DIM && height <= COMPACT_TILE_RECT_MAX_DIM
    }

    /// Returns the per-rect wire byte length (`8` compact, `16` wide) for a
    /// `width x height` frame.
    #[inline]
    pub const fn wire_len_for_frame(width: u32, height: u32) -> usize {
        if Self::uses_compact_wire(width, height) {
            TILE_RECT_COMPACT_LEN
        } else {
            TILE_RECT_WIDE_LEN
        }
    }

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

    #[inline]
    fn checked_end(self) -> Result<(u32, u32)> {
        let x1 = self
            .x
            .checked_add(self.w)
            .context(loc!(), "TileRect x + w overflow")?;
        let y1 = self
            .y
            .checked_add(self.h)
            .context(loc!(), "TileRect y + h overflow")?;
        Ok((x1, y1))
    }

    /// Validates that `self` is non-empty, within [`TILE_PIXELS`], and strictly
    /// inside `[0, width) x [0, height)` without integer overflow.
    #[inline]
    pub fn validate_in_bounds(self, width: u32, height: u32) -> Result<usize> {
        let pixels = self.checked_pixels().location(loc!())?;
        let (x1, y1) = self.checked_end().location(loc!())?;
        if x1 > width || y1 > height {
            bail!("TileRect {self:?} out of bounds for {width}x{height}");
        }
        Ok(pixels)
    }

    /// Returns `true` if `self` and `other` share at least one pixel.
    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        if self.w == 0 || self.h == 0 || other.w == 0 || other.h == 0 {
            return false;
        }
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

    fn write_framed_compact<W: Write>(self, stream: &mut W) -> Result<()> {
        if self.w == 0 || self.h == 0 {
            bail!("empty TileRect: {self:?}");
        }
        let x = u16::try_from(self.x).context(loc!(), "compact TileRect x exceeds u16::MAX")?;
        let y = u16::try_from(self.y).context(loc!(), "compact TileRect y exceeds u16::MAX")?;
        let w_m1 = u16::try_from(self.w - 1).context(
            loc!(),
            "compact TileRect w exceeds COMPACT_TILE_RECT_MAX_DIM",
        )?;
        let h_m1 = u16::try_from(self.h - 1).context(
            loc!(),
            "compact TileRect h exceeds COMPACT_TILE_RECT_MAX_DIM",
        )?;
        write_fixed::<TILE_RECT_COMPACT_LEN, _>(stream, |cur| {
            cur.put_u16(x);
            cur.put_u16(y);
            cur.put_u16(w_m1);
            cur.put_u16(h_m1);
        })
    }

    fn read_framed_compact<R: Read>(stream: &mut R) -> Result<(Self, usize)> {
        let rect = read_fixed::<TILE_RECT_COMPACT_LEN, _, _>(stream, |cur| {
            let x = u32::from(cur.get_u16());
            let y = u32::from(cur.get_u16());
            let w = u32::from(cur.get_u16()) + 1;
            let h = u32::from(cur.get_u16()) + 1;
            Ok(Self { x, y, w, h })
        })?;
        let pixels = rect.checked_pixels().location(loc!())?;
        Ok((rect, pixels))
    }

    fn write_framed_wide<W: Write>(self, stream: &mut W) -> Result<()> {
        write_fixed::<TILE_RECT_WIDE_LEN, _>(stream, |cur| {
            cur.put_u32(self.x);
            cur.put_u32(self.y);
            cur.put_u32(self.w);
            cur.put_u32(self.h);
        })
    }

    fn read_framed_wide<R: Read>(stream: &mut R) -> Result<(Self, usize)> {
        let rect = read_fixed::<TILE_RECT_WIDE_LEN, _, _>(stream, |cur| {
            Ok(Self {
                x: cur.get_u32(),
                y: cur.get_u32(),
                w: cur.get_u32(),
                h: cur.get_u32(),
            })
        })?;
        let pixels = rect.checked_pixels().location(loc!())?;
        Ok((rect, pixels))
    }

    fn write_relative_framed<W: Write>(self, parent: Self, stream: &mut W) -> Result<()> {
        if self.w == 0 || self.h == 0 || self.x < parent.x || self.y < parent.y {
            bail!("SubTile {self:?} invalid relative to parent {parent:?}");
        }
        let dx = u8::try_from(self.x - parent.x).context(loc!(), "SubTile dx exceeds u8::MAX")?;
        let dy = u8::try_from(self.y - parent.y).context(loc!(), "SubTile dy exceeds u8::MAX")?;
        let dw_m1 = u8::try_from(self.w - 1).context(loc!(), "SubTile width exceeds TILE_W")?;
        let dh_m1 = u8::try_from(self.h - 1).context(loc!(), "SubTile height exceeds TILE_H")?;
        write_fixed::<SUBTILE_RECT_WIRE_LEN, _>(stream, |cur| {
            cur.put_u8(dx);
            cur.put_u8(dy);
            cur.put_u8(dw_m1);
            cur.put_u8(dh_m1);
        })
    }

    fn read_relative_framed<R: Read>(parent: Self, stream: &mut R) -> Result<(Self, usize)> {
        let rect = read_fixed::<SUBTILE_RECT_WIRE_LEN, _, _>(stream, |cur| {
            let dx = u32::from(cur.get_u8());
            let dy = u32::from(cur.get_u8());
            let w = u32::from(cur.get_u8()) + 1;
            let h = u32::from(cur.get_u8()) + 1;
            let x = parent
                .x
                .checked_add(dx)
                .context(loc!(), "SubTile x overflow")?;
            let y = parent
                .y
                .checked_add(dy)
                .context(loc!(), "SubTile y overflow")?;
            Ok(Self { x, y, w, h })
        })?;
        let pixels = rect.checked_pixels().location(loc!())?;
        Ok((rect, pixels))
    }
}

/// Maximum number of disjoint 2D [`CopyRect`] blits carried by a single
/// incremental frame.
pub const MAX_COPY_RECTS: usize = 8;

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
        let (src_x1, src_y1) = self.src_rect().checked_end().location(loc!())?;
        let (dst_x1, dst_y1) = self.dst_rect().checked_end().location(loc!())?;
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
    pub const fn dst_damage_rect(self) -> DamageRect {
        DamageRect::new(
            self.dst_x as i32,
            self.dst_y as i32,
            self.w as i32,
            self.h as i32,
        )
    }

    fn write_framed<W: Write>(self, stream: &mut W) -> Result<()> {
        write_fixed::<COPY_RECT_LEN, _>(stream, |cur| {
            cur.put_u32(self.src_x);
            cur.put_u32(self.src_y);
            cur.put_u32(self.dst_x);
            cur.put_u32(self.dst_y);
            cur.put_u32(self.w);
            cur.put_u32(self.h);
        })
    }

    fn read_framed<R: Read>(stream: &mut R) -> Result<Self> {
        read_fixed::<COPY_RECT_LEN, _, _>(stream, |cur| {
            Ok(Self {
                src_x: cur.get_u32(),
                src_y: cur.get_u32(),
                dst_x: cur.get_u32(),
                dst_y: cur.get_u32(),
                w: cur.get_u32(),
                h: cur.get_u32(),
            })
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

/// Shared 37-byte big-endian prefix for [`RawBufferHeader`] and video frames:
/// `frame_seq (8) | client (8) | surface (8) | width (4) | height (4) | stride (4) | format (1)`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct FrameHeaderPrefix {
    pub frame_seq: u64,
    pub client: u64,
    pub surface: u64,
    pub metadata: BufferMetadata,
}

impl FrameHeaderPrefix {
    pub fn put(
        frame_seq: u64,
        client: u64,
        surface: u64,
        metadata: BufferMetadata,
        buf: &mut impl BufMut,
    ) {
        buf.put_u64(frame_seq);
        buf.put_u64(client);
        buf.put_u64(surface);
        buf.put_i32(metadata.width);
        buf.put_i32(metadata.height);
        buf.put_i32(metadata.stride);
        buf.put_u8(metadata.format.into());
    }

    pub fn get_from(buf: &mut impl Buf) -> Result<Self> {
        let frame_seq = buf.get_u64();
        let client = buf.get_u64();
        let surface = buf.get_u64();
        let width = buf.get_i32();
        let height = buf.get_i32();
        let stride = buf.get_i32();
        let format = decode_tag(buf.get_u8(), "BufferFormat")?;
        let metadata = BufferMetadata {
            width,
            height,
            stride,
            format,
        };
        metadata.validate().location(loc!())?;
        Ok(Self {
            frame_seq,
            client,
            surface,
            metadata,
        })
    }
}

#[inline]
fn validate_tile_count(n_tiles: usize, width: u32, height: u32) -> Result<()> {
    let max_tiles = (u64::from(width) * u64::from(height)).min(MAX_FRAME_TILES as u64);
    if n_tiles as u64 > max_tiles {
        bail!("tile count {n_tiles} exceeds maximum {max_tiles} for {width}x{height}");
    }
    Ok(())
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RawBufferHeader {
    pub frame_seq: u64,
    pub client: u64,
    pub surface: u64,
    pub metadata: BufferMetadata,
    pub incremental: bool,
    pub copy_rects: Vec<CopyRect>,
    /// When `Some(cfg)`, the decoder resets its connection-wide tile cache in
    /// band to `cfg` (subject to its local cap) before decoding any tiles in
    /// this frame.
    pub reset_tile_cache: Option<TileCacheConfig>,
    /// In-band session band-dictionary lifecycle operations applied after any
    /// `reset_tile_cache` and before decoding tiles in this frame.
    pub dict_ops: Vec<BandDictOp>,
    /// Monotonic tile-cache sequence number assigned by the encoder to each
    /// frame that participates in the active RAM tile-cache session (`0` when
    /// the tile cache is disabled or untracked).
    pub cache_seq: u64,
    pub tile_rects: Vec<TileRect>,
}

pub const RAW_BUFFER_HEADER_LEN: usize = 42;
const HEADER_FLAG_INCREMENTAL: u8 = 0x01;
const HEADER_FLAG_COPY_RECTS: u8 = 0x02;
const HEADER_FLAG_RESET_TILE_CACHE: u8 = 0x04;
const HEADER_FLAG_BAND_DICT_OPS: u8 = 0x08;
const HEADER_FLAG_CACHE_SEQ: u8 = 0x10;
const HEADER_FLAGS_VALID: u8 = HEADER_FLAG_INCREMENTAL
    | HEADER_FLAG_COPY_RECTS
    | HEADER_FLAG_RESET_TILE_CACHE
    | HEADER_FLAG_BAND_DICT_OPS
    | HEADER_FLAG_CACHE_SEQ;

impl RawBufferHeader {
    /// Validates buffer metadata, `CopyRect` invariants, `TileCacheConfig`
    /// reset bounds, `BandDictOp` payloads, tile count, and per-tile rectangle bounds.
    pub fn validate(&self) -> Result<()> {
        self.metadata.validate().location(loc!())?;
        let width = self.metadata.width as u32;
        let height = self.metadata.height as u32;
        if !self.copy_rects.is_empty() {
            if !self.incremental {
                bail!("non-incremental RawBufferHeader cannot carry CopyRects");
            }
            validate_copy_rects(&self.copy_rects, width, height).location(loc!())?;
        }
        if let Some(cfg) = self.reset_tile_cache {
            cfg.validate().location(loc!())?;
        }
        if self.dict_ops.len() > MAX_HEADER_BAND_DICT_OPS {
            bail!(
                "dict_ops len {} exceeds MAX_HEADER_BAND_DICT_OPS ({MAX_HEADER_BAND_DICT_OPS})",
                self.dict_ops.len()
            );
        }
        for op in &self.dict_ops {
            op.validate().location(loc!())?;
        }
        validate_tile_count(self.tile_rects.len(), width, height).location(loc!())?;
        for &rect in &self.tile_rects {
            rect.validate_in_bounds(width, height).location(loc!())?;
        }
        Ok(())
    }
}

impl Framed for RawBufferHeader {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.validate().location(loc!())?;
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
        if !self.dict_ops.is_empty() {
            flags |= HEADER_FLAG_BAND_DICT_OPS;
        }
        if self.cache_seq != 0 {
            flags |= HEADER_FLAG_CACHE_SEQ;
        }
        write_fixed::<RAW_BUFFER_HEADER_LEN, _>(stream, |cur| {
            FrameHeaderPrefix::put(
                self.frame_seq,
                self.client,
                self.surface,
                self.metadata,
                cur,
            );
            cur.put_u8(flags);
            cur.put_u32(self.tile_rects.len() as u32);
        })
        .location(loc!())?;
        if !self.copy_rects.is_empty() {
            (self.copy_rects.len() as u8)
                .framed_write(stream)
                .location(loc!())?;
            for &cr in &self.copy_rects {
                cr.write_framed(stream).location(loc!())?;
            }
        }
        if let Some(cfg) = self.reset_tile_cache {
            write_fixed::<{ TileCacheConfig::WIRE_LEN }, _>(stream, |cur| cfg.put_to(cur))
                .location(loc!())?;
        }
        if !self.dict_ops.is_empty() {
            (self.dict_ops.len() as u8)
                .framed_write(stream)
                .location(loc!())?;
            for op in &self.dict_ops {
                op.write_framed(stream).location(loc!())?;
            }
        }
        if self.cache_seq != 0 {
            self.cache_seq.framed_write(stream).location(loc!())?;
        }
        let compact =
            TileRect::uses_compact_wire(self.metadata.width as u32, self.metadata.height as u32);
        for &rect in &self.tile_rects {
            if compact {
                rect.write_framed_compact(stream).location(loc!())?;
            } else {
                rect.write_framed_wide(stream).location(loc!())?;
            }
        }
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let (prefix, flags, n_tiles) = read_fixed::<RAW_BUFFER_HEADER_LEN, _, _>(stream, |cur| {
            let prefix = FrameHeaderPrefix::get_from(cur).location(loc!())?;
            let flags = cur.get_u8();
            if (flags & !HEADER_FLAGS_VALID) != 0 {
                bail!("invalid RawBufferHeader flags: {flags}");
            }
            if (flags & HEADER_FLAG_COPY_RECTS) != 0 && (flags & HEADER_FLAG_INCREMENTAL) == 0 {
                bail!("invalid RawBufferHeader flags: {flags} (CopyRects require incremental)");
            }
            let n_tiles = cur.get_u32() as usize;
            validate_tile_count(
                n_tiles,
                prefix.metadata.width as u32,
                prefix.metadata.height as u32,
            )
            .location(loc!())?;
            Ok((prefix, flags, n_tiles))
        })
        .location(loc!())?;
        let width_u32 = prefix.metadata.width as u32;
        let height_u32 = prefix.metadata.height as u32;
        let copy_rects = if (flags & HEADER_FLAG_COPY_RECTS) != 0 {
            let count = usize::from(u8::framed_read(stream).location(loc!())?);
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
        let reset_tile_cache = if (flags & HEADER_FLAG_RESET_TILE_CACHE) != 0 {
            Some(
                read_fixed::<{ TileCacheConfig::WIRE_LEN }, _, _>(
                    stream,
                    TileCacheConfig::get_from,
                )
                .location(loc!())?,
            )
        } else {
            None
        };
        let dict_ops = if (flags & HEADER_FLAG_BAND_DICT_OPS) != 0 {
            let n_ops = usize::from(u8::framed_read(stream).location(loc!())?);
            if n_ops == 0 || n_ops > MAX_HEADER_BAND_DICT_OPS {
                bail!("invalid BandDictOp count {n_ops}: expected 1..={MAX_HEADER_BAND_DICT_OPS}");
            }
            let mut ops = Vec::with_capacity(n_ops);
            for _ in 0..n_ops {
                ops.push(BandDictOp::read_framed(stream).location(loc!())?);
            }
            ops
        } else {
            Vec::new()
        };
        let cache_seq = if (flags & HEADER_FLAG_CACHE_SEQ) != 0 {
            let seq = u64::framed_read(stream).location(loc!())?;
            if seq == 0 {
                bail!("invalid RawBufferHeader cache_seq: 0 with HEADER_FLAG_CACHE_SEQ set");
            }
            seq
        } else {
            0
        };
        let compact = TileRect::uses_compact_wire(width_u32, height_u32);
        let mut tile_rects = Vec::with_capacity(n_tiles.min(1024));
        for _ in 0..n_tiles {
            let (rect, _) = if compact {
                TileRect::read_framed_compact(stream).location(loc!())?
            } else {
                TileRect::read_framed_wide(stream).location(loc!())?
            };
            rect.validate_in_bounds(width_u32, height_u32)
                .location(loc!())?;
            tile_rects.push(rect);
        }
        Ok(Self {
            frame_seq: prefix.frame_seq,
            client: prefix.client,
            surface: prefix.surface,
            metadata: prefix.metadata,
            incremental: (flags & HEADER_FLAG_INCREMENTAL) != 0,
            copy_rects,
            reset_tile_cache,
            dict_ops,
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

/// Pure-arithmetic equivalent of libzstd's `ZSTD_COMPRESSBOUND` macro so wire
/// bounds validation works identically under `--no-default-features` and Miri
/// without calling C FFI.
#[inline]
pub const fn zstd_compress_bound(src_size: usize) -> usize {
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

#[inline]
fn validate_exact_len(actual: usize, expected: usize, label: &str) -> Result<()> {
    if actual != expected {
        bail!("{label} len {actual} != expected {expected}");
    }
    Ok(())
}

#[inline]
fn validate_zstd_len(actual: usize, expected_uncompressed: usize, label: &str) -> Result<()> {
    let max_len = zstd_compress_bound(expected_uncompressed);
    if actual > max_len {
        bail!("{label} len {actual} exceeds compress_bound {max_len}");
    }
    Ok(())
}

#[derive(Clone, Eq, PartialEq)]
pub enum EncodedBytes {
    Uncompressed(Vec<u8>),
    Zstd(Vec<u8>),
}

impl EncodedBytes {
    #[inline]
    pub const fn len(&self) -> usize {
        match self {
            Self::Uncompressed(data) | Self::Zstd(data) => data.len(),
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn shrink_excess_capacity(&mut self) {
        match self {
            Self::Uncompressed(data) | Self::Zstd(data) => shrink_vec_if_excess(data),
        }
    }

    fn validate(&self, expected_uncompressed_len: usize) -> Result<()> {
        match self {
            Self::Uncompressed(data) => validate_exact_len(
                data.len(),
                expected_uncompressed_len,
                "uncompressed payload",
            ),
            Self::Zstd(data) => {
                validate_zstd_len(data.len(), expected_uncompressed_len, "zstd payload")
            },
        }
    }

    fn write_framed<W: Write>(
        &self,
        expected_uncompressed_len: usize,
        stream: &mut W,
    ) -> Result<()> {
        self.validate(expected_uncompressed_len).location(loc!())?;
        let (tag, data) = match self {
            Self::Uncompressed(data) => (CompressionTag::Uncompressed, data),
            Self::Zstd(data) => (CompressionTag::Zstd, data),
        };
        u8::from(tag).framed_write(stream).location(loc!())?;
        data.framed_write(stream).location(loc!())
    }

    fn read_framed<R: Read>(expected_uncompressed_len: usize, stream: &mut R) -> Result<Self> {
        match read_tag(stream, "EncodedBytes").location(loc!())? {
            CompressionTag::Uncompressed => Ok(Self::Uncompressed(
                read_exact_len_vec(stream, expected_uncompressed_len, "uncompressed payload")
                    .location(loc!())?,
            )),
            CompressionTag::Zstd => Ok(Self::Zstd(
                read_bounded_vec(stream, zstd_compress_bound(expected_uncompressed_len))
                    .location(loc!())?,
            )),
        }
    }

    fn validate_range(
        &self,
        min_uncompressed_len: usize,
        max_uncompressed_len: usize,
    ) -> Result<()> {
        match self {
            Self::Uncompressed(data) => {
                if !(min_uncompressed_len..=max_uncompressed_len).contains(&data.len()) {
                    bail!(
                        "uncompressed payload len {} outside {min_uncompressed_len}..={max_uncompressed_len}",
                        data.len()
                    );
                }
                Ok(())
            },
            Self::Zstd(data) => {
                if data.is_empty() {
                    bail!("empty zstd payload");
                }
                validate_zstd_len(data.len(), max_uncompressed_len, "zstd payload")
            },
        }
    }

    fn write_framed_range<W: Write>(
        &self,
        min_uncompressed_len: usize,
        max_uncompressed_len: usize,
        stream: &mut W,
    ) -> Result<()> {
        self.validate_range(min_uncompressed_len, max_uncompressed_len)
            .location(loc!())?;
        let (tag, data) = match self {
            Self::Uncompressed(data) => (CompressionTag::Uncompressed, data),
            Self::Zstd(data) => (CompressionTag::Zstd, data),
        };
        u8::from(tag).framed_write(stream).location(loc!())?;
        data.framed_write(stream).location(loc!())
    }

    fn read_framed_range<R: Read>(
        min_uncompressed_len: usize,
        max_uncompressed_len: usize,
        stream: &mut R,
    ) -> Result<Self> {
        match read_tag(stream, "EncodedBytes").location(loc!())? {
            CompressionTag::Uncompressed => {
                let len = u32::framed_read(stream).location(loc!())? as usize;
                if !(min_uncompressed_len..=max_uncompressed_len).contains(&len) {
                    bail!(
                        "uncompressed payload len {len} outside {min_uncompressed_len}..={max_uncompressed_len}"
                    );
                }
                Ok(Self::Uncompressed(
                    read_exact_vec(stream, len).location(loc!())?,
                ))
            },
            CompressionTag::Zstd => {
                let data = read_bounded_vec(stream, zstd_compress_bound(max_uncompressed_len))
                    .location(loc!())?;
                if data.is_empty() {
                    bail!("empty zstd payload");
                }
                Ok(Self::Zstd(data))
            },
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

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
enum AlphaChannelTag {
    Constant = 0,
    Uncompressed = 1,
    Zstd = 2,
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
        if matches!(self, Self::Omitted) {
            return Ok(());
        }
        if !has_alpha {
            bail!("non-omitted AlphaChannel on Xrgb8888 buffer");
        }
        match self {
            Self::Omitted | Self::Constant(_) => Ok(()),
            Self::Uncompressed(data) => {
                validate_exact_len(data.len(), expected_pixels, "uncompressed alpha")
            },
            Self::Zstd(data) => validate_zstd_len(data.len(), expected_pixels, "zstd alpha"),
        }
    }

    fn write_framed<W: Write>(&self, expected_pixels: usize, stream: &mut W) -> Result<()> {
        self.validate(expected_pixels, true).location(loc!())?;
        let (tag, data) = match self {
            Self::Omitted => bail!("attempted to write omitted AlphaChannel"),
            Self::Constant(a) => {
                return stream
                    .write_all(&[AlphaChannelTag::Constant.into(), *a])
                    .location(loc!());
            },
            Self::Uncompressed(data) => (AlphaChannelTag::Uncompressed, data),
            Self::Zstd(data) => (AlphaChannelTag::Zstd, data),
        };
        u8::from(tag).framed_write(stream).location(loc!())?;
        data.framed_write(stream).location(loc!())
    }

    fn read_framed<R: Read>(expected_pixels: usize, stream: &mut R) -> Result<Self> {
        match read_tag(stream, "AlphaChannel").location(loc!())? {
            AlphaChannelTag::Constant => {
                Ok(Self::Constant(u8::framed_read(stream).location(loc!())?))
            },
            AlphaChannelTag::Uncompressed => Ok(Self::Uncompressed(
                read_exact_len_vec(stream, expected_pixels, "uncompressed alpha")
                    .location(loc!())?,
            )),
            AlphaChannelTag::Zstd => Ok(Self::Zstd(
                read_bounded_vec(stream, zstd_compress_bound(expected_pixels)).location(loc!())?,
            )),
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
pub fn max_jpeg_bytes(pixels: usize) -> usize {
    pixels * 6 + 65_536
}

/// Minimum wire tile width/height accepted for [`LeafPayload::StripRans`].
pub(crate) const STRIP_RANS_MIN_DIM: usize = 32;

/// Maximum wire tile width/height accepted for [`LeafPayload::StripRans`].
pub(crate) const STRIP_RANS_MAX_DIM: usize = TILE_W;

/// Returns `true` iff `rect` has valid wire dimensions for
/// [`LeafPayload::StripRans`].
#[inline]
pub(crate) const fn is_valid_strip_rans_rect(rect: TileRect) -> bool {
    let w = rect.w as usize;
    let h = rect.h as usize;
    w >= STRIP_RANS_MIN_DIM
        && w <= STRIP_RANS_MAX_DIM
        && h >= STRIP_RANS_MIN_DIM
        && h <= STRIP_RANS_MAX_DIM
}

/// Strict O(1) upper bound on valid [`LeafPayload::StripRans`] wire payload
/// length for a validated `rect`, enforced before allocating on wire reads.
#[inline]
pub(crate) const fn max_strip_rans_bytes(rect: TileRect) -> usize {
    const BANDS: usize = 8;
    const MAX_TABLE_HEADER_BYTES: usize = 3 * (1 + 8 * (4 + 31 * 2));
    const FIXED_META_BYTES: usize = 4 * 3 + 3 + 32 * 4;
    let bh = (rect.h as usize).div_ceil(BANDS);
    let pw = (rect.w as usize).next_multiple_of(4);
    let total_syms = 3 * bh * pw * BANDS;
    MAX_TABLE_HEADER_BYTES + FIXED_META_BYTES + total_syms * 3
}

/// Maximum sub-tiles permitted inside a single [`TilePayload::Split`] tile
/// (up to four `128x128` quadrants, each optionally 1-cut guillotine-split into
/// two leaves).
pub(crate) const MAX_SPLIT_SUBTILES: usize = 8;

/// Minimum width and height (pixels) for a `<= 128x128` tile to be split into
/// two guillotine sub-tiles.
pub(crate) const MIN_SPLIT_DIM: u32 = 32;

/// Returns `true` iff `rect` fits inside a `TILE_W x TILE_H` tile and may be
/// subdivided into `2..=MAX_SPLIT_SUBTILES` sub-tiles (either exceeding a
/// single `128x128` quadrant, or at least `MIN_SPLIT_DIM x MIN_SPLIT_DIM` for a
/// 1-cut guillotine split).
#[inline]
pub(crate) fn is_splittable_rect(rect: TileRect) -> bool {
    rect.w <= TILE_W as u32
        && rect.h <= TILE_H as u32
        && (rect.w > SUBTILE_W as u32
            || rect.h > SUBTILE_H as u32
            || (rect.w >= MIN_SPLIT_DIM && rect.h >= MIN_SPLIT_DIM))
}

/// Validates that `sub_rect` is non-empty, strictly within `parent`, and
/// disjoint from every rect in `prior`.
fn validate_sub_rect_step(
    parent: TileRect,
    prior: &[SubTile],
    sub_rect: TileRect,
) -> Result<usize> {
    let sub_px = sub_rect.checked_pixels().location(loc!())?;
    let (parent_x1, parent_y1) = parent.checked_end().location(loc!())?;
    let (sx1, sy1) = sub_rect.checked_end().location(loc!())?;
    if sub_rect.x < parent.x || sub_rect.y < parent.y || sx1 > parent_x1 || sy1 > parent_y1 {
        bail!("SubTile {sub_rect:?} lies outside parent TileRect {parent:?}");
    }
    if prior.iter().any(|prev| prev.rect.overlaps(sub_rect)) {
        bail!("SubTile {sub_rect:?} overlaps an earlier sub-tile in parent {parent:?}");
    }
    Ok(sub_px)
}

/// Validates that `sub_tiles` forms a strict non-overlapping partition of
/// splittable `parent` (`2..=MAX_SPLIT_SUBTILES` sub-tiles covering exact area
/// `parent.w * parent.h`).
pub fn validate_split_rects(parent: TileRect, sub_tiles: &[SubTile]) -> Result<()> {
    if !is_splittable_rect(parent) {
        bail!("Split payload on non-splittable tile {parent:?}");
    }
    if !(2..=MAX_SPLIT_SUBTILES).contains(&sub_tiles.len()) {
        bail!(
            "invalid Split sub-tile count {}: expected 2..={MAX_SPLIT_SUBTILES}",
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
        quality: JpegQuality,
        data: Vec<u8>,
        alpha: AlphaChannel,
    },
    BandRepRow {
        /// Session band dictionary ID (`0` = stateless `BRep_PTmplSC_ST`,
        /// non-zero = dict-backed `BRep_DPTmplSC_DB_XS`).
        dict_id: u32,
        is_rep: Vec<u8>,
        fallback_bg: Option<[u8; 3]>,
        color: EncodedBytes,
        alpha: AlphaChannel,
    },
    StripRans {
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

#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
enum PayloadTag {
    SolidOpaque = 0,
    SolidAlpha = 1,
    PaletteOpaque = 2,
    PaletteAlpha = 3,
    AosOpaque = 4,
    AosAlpha = 5,
    JpegOpaque = 6,
    JpegAlpha = 7,
    Split = 8,
    CacheHit = 9,
    BandRepRowOpaque = 10,
    BandRepRowAlpha = 11,
    BandRepRowDictOpaque = 12,
    BandRepRowDictAlpha = 13,
    StripRansOpaque = 14,
    StripRansAlpha = 15,
}

impl PayloadTag {
    #[inline]
    const fn has_alpha(self) -> bool {
        matches!(
            self,
            Self::SolidAlpha
                | Self::PaletteAlpha
                | Self::AosAlpha
                | Self::JpegAlpha
                | Self::BandRepRowAlpha
                | Self::BandRepRowDictAlpha
                | Self::StripRansAlpha
        )
    }

    #[inline]
    const fn has_band_dict(self) -> bool {
        matches!(self, Self::BandRepRowDictOpaque | Self::BandRepRowDictAlpha)
    }
}

const PAYLOAD_FLAG_CACHE_PUT: u8 = 0x80;
const PAYLOAD_FLAG_CACHE_PUT_MAIN: u8 = 0x40;
const PAYLOAD_FLAGS_CACHE_PUT: u8 = PAYLOAD_FLAG_CACHE_PUT | PAYLOAD_FLAG_CACHE_PUT_MAIN;

fn write_payload_tag<W: Write>(
    tag: PayloadTag,
    cache_put: Option<CachePut>,
    stream: &mut W,
) -> Result<()> {
    let raw_tag = u8::from(tag);
    match cache_put {
        Some(put) => {
            let flags = if put.admit_main {
                PAYLOAD_FLAGS_CACHE_PUT
            } else {
                PAYLOAD_FLAG_CACHE_PUT
            };
            write_fixed::<4, _>(stream, |cur| {
                cur.put_u8(raw_tag | flags);
                cur.put_uint(u64::from(put.slot_id), 3);
            })
        },
        None => raw_tag.framed_write(stream).location(loc!()),
    }
}

impl LeafPayload {
    const fn wire_tag(&self) -> PayloadTag {
        match self {
            Self::Solid(px) if px[3] == 0xFF => PayloadTag::SolidOpaque,
            Self::Solid(_) => PayloadTag::SolidAlpha,
            Self::Palette {
                has_alpha: true, ..
            } => PayloadTag::PaletteAlpha,
            Self::Palette { .. } => PayloadTag::PaletteOpaque,
            Self::AosZstd {
                alpha: AlphaChannel::Omitted,
                ..
            } => PayloadTag::AosOpaque,
            Self::AosZstd { .. } => PayloadTag::AosAlpha,
            Self::Jpeg {
                alpha: AlphaChannel::Omitted,
                ..
            } => PayloadTag::JpegOpaque,
            Self::Jpeg { .. } => PayloadTag::JpegAlpha,
            Self::BandRepRow {
                dict_id: 0,
                alpha: AlphaChannel::Omitted,
                ..
            } => PayloadTag::BandRepRowOpaque,
            Self::BandRepRow { dict_id: 0, .. } => PayloadTag::BandRepRowAlpha,
            Self::BandRepRow {
                alpha: AlphaChannel::Omitted,
                ..
            } => PayloadTag::BandRepRowDictOpaque,
            Self::BandRepRow { .. } => PayloadTag::BandRepRowDictAlpha,
            Self::StripRans {
                alpha: AlphaChannel::Omitted,
                ..
            } => PayloadTag::StripRansOpaque,
            Self::StripRans { .. } => PayloadTag::StripRansAlpha,
        }
    }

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
            Self::BandRepRow {
                dict_id,
                is_rep,
                fallback_bg,
                color,
                alpha,
            } => {
                usize::from(*dict_id != 0) * 4
                    + is_rep.len()
                    + usize::from(fallback_bg.is_some()) * 3
                    + color.len()
                    + alpha.payload_len()
            },
            Self::StripRans { data, alpha } => data.len() + alpha.payload_len(),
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
            Self::BandRepRow {
                is_rep,
                color,
                alpha,
                ..
            } => {
                shrink_vec_if_excess(is_rep);
                color.shrink_excess_capacity();
                alpha.shrink_excess_capacity();
            },
            Self::StripRans { data, alpha } => {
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
                validate_exact_len(predictors.len(), expected_pred_len, "predictors")?;
                color.validate(pixels * 3).location(loc!())?;
                alpha.validate(pixels, has_alpha).location(loc!())
            },
            Self::Jpeg {
                quality: _,
                data,
                alpha,
            } => {
                let max_bytes = max_jpeg_bytes(pixels);
                if data.is_empty() || data.len() > max_bytes {
                    bail!(
                        "invalid JPEG payload len {} (expected 1..={max_bytes})",
                        data.len()
                    );
                }
                alpha.validate(pixels, has_alpha).location(loc!())
            },
            Self::BandRepRow {
                dict_id,
                is_rep,
                fallback_bg,
                color,
                alpha,
            } => {
                let plan = if *dict_id != 0 {
                    if fallback_bg.is_some() {
                        bail!("dict-backed BandRepRow cannot carry fallback_bg");
                    }
                    BandRepRowPlan::from_wire_bytes_dict_bounds(
                        rect.w as usize,
                        rect.h as usize,
                        is_rep,
                    )
                    .location(loc!())?
                } else {
                    let plan =
                        BandRepRowPlan::from_wire_bytes(rect.w as usize, rect.h as usize, is_rep)
                            .location(loc!())?;
                    if fallback_bg.is_some() != plan.needs_fallback_bg {
                        bail!(
                            "BandRepRow fallback_bg presence ({}) disagrees with plan ({})",
                            fallback_bg.is_some(),
                            plan.needs_fallback_bg
                        );
                    }
                    plan
                };
                color
                    .validate_range(plan.min_stream_len, plan.max_stream_len)
                    .location(loc!())?;
                alpha.validate(pixels, has_alpha).location(loc!())
            },
            Self::StripRans { data, alpha } => {
                if !is_valid_strip_rans_rect(rect) {
                    bail!("invalid StripRans tile dimensions {}x{}", rect.w, rect.h);
                }
                let max_bytes = max_strip_rans_bytes(rect);
                if data.is_empty() || data.len() > max_bytes {
                    bail!(
                        "invalid StripRans payload len {} (expected 1..={max_bytes})",
                        data.len()
                    );
                }
                alpha.validate(pixels, has_alpha).location(loc!())
            },
        }
    }

    /// Writes the wire body of a pre-validated [`LeafPayload`] after its tag
    /// (and optional `CachePut` slot ID) have already been emitted.
    fn write_body_framed<W: Write>(
        &self,
        rect: TileRect,
        pixels: usize,
        stream: &mut W,
    ) -> Result<()> {
        match self {
            Self::Solid(px) => {
                if px[3] == 0xFF {
                    stream.write_all(&px[0..3]).location(loc!())?;
                } else {
                    stream.write_all(px).location(loc!())?;
                }
            },
            Self::Palette {
                has_alpha: pal_alpha,
                palette,
                data,
            } => {
                let entry_bytes = if *pal_alpha { 4 } else { 3 };
                let n_colors = palette.len() / entry_bytes;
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
                stream.write_all(predictors).location(loc!())?;
                color.write_framed(pixels * 3, stream).location(loc!())?;
                if !matches!(alpha, AlphaChannel::Omitted) {
                    alpha.write_framed(pixels, stream).location(loc!())?;
                }
            },
            Self::Jpeg {
                quality,
                data,
                alpha,
            } => {
                quality.get().framed_write(stream).location(loc!())?;
                data.framed_write(stream).location(loc!())?;
                if !matches!(alpha, AlphaChannel::Omitted) {
                    alpha.write_framed(pixels, stream).location(loc!())?;
                }
            },
            Self::BandRepRow {
                dict_id,
                is_rep,
                fallback_bg,
                color,
                alpha,
            } => {
                let plan = if *dict_id != 0 {
                    dict_id.framed_write(stream).location(loc!())?;
                    BandRepRowPlan::from_wire_bytes_dict_bounds(
                        rect.w as usize,
                        rect.h as usize,
                        is_rep,
                    )
                    .location(loc!())?
                } else {
                    BandRepRowPlan::from_wire_bytes(rect.w as usize, rect.h as usize, is_rep)
                        .location(loc!())?
                };
                stream.write_all(is_rep).location(loc!())?;
                if let Some(bg) = fallback_bg {
                    stream.write_all(bg).location(loc!())?;
                }
                color
                    .write_framed_range(plan.min_stream_len, plan.max_stream_len, stream)
                    .location(loc!())?;
                if !matches!(alpha, AlphaChannel::Omitted) {
                    alpha.write_framed(pixels, stream).location(loc!())?;
                }
            },
            Self::StripRans { data, alpha } => {
                data.framed_write(stream).location(loc!())?;
                if !matches!(alpha, AlphaChannel::Omitted) {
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
        self.validate(rect, pixels, has_alpha).location(loc!())?;
        u8::from(self.wire_tag())
            .framed_write(stream)
            .location(loc!())?;
        self.write_body_framed(rect, pixels, stream)
    }

    fn read_framed_with_tag<R: Read>(
        tag: PayloadTag,
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        if tag.has_alpha() && !has_alpha {
            bail!("unexpected translucent {tag:?} payload on Xrgb8888 buffer");
        }
        match tag {
            PayloadTag::SolidOpaque => {
                let mut bgr = [0u8; 3];
                stream.read_exact(&mut bgr).location(loc!())?;
                Ok(Self::Solid([bgr[0], bgr[1], bgr[2], 0xFF]))
            },
            PayloadTag::SolidAlpha => {
                let mut bgra = [0u8; 4];
                stream.read_exact(&mut bgra).location(loc!())?;
                Ok(Self::Solid(bgra))
            },
            PayloadTag::PaletteOpaque | PayloadTag::PaletteAlpha => {
                let pal_alpha = tag.has_alpha();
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
            PayloadTag::AosOpaque | PayloadTag::AosAlpha => {
                let pred_len = (rect.h as usize).div_ceil(4);
                let predictors = read_exact_vec(stream, pred_len).location(loc!())?;
                let color = EncodedBytes::read_framed(pixels * 3, stream).location(loc!())?;
                let alpha = if tag.has_alpha() {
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
            PayloadTag::JpegOpaque | PayloadTag::JpegAlpha => {
                let quality =
                    JpegQuality::new(u8::framed_read(stream).location(loc!())?).location(loc!())?;
                let data = read_bounded_vec(stream, max_jpeg_bytes(pixels)).location(loc!())?;
                if data.is_empty() {
                    bail!("empty JPEG payload");
                }
                let alpha = if tag.has_alpha() {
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
            PayloadTag::BandRepRowOpaque
            | PayloadTag::BandRepRowAlpha
            | PayloadTag::BandRepRowDictOpaque
            | PayloadTag::BandRepRowDictAlpha => {
                let th = rect.h as usize;
                if th > TILE_H {
                    bail!("BandRepRow tile height {th} exceeds TILE_H ({TILE_H})");
                }
                let dict_id = if tag.has_band_dict() {
                    let id = u32::framed_read(stream).location(loc!())?;
                    if id == 0 {
                        bail!("invalid BandRepRowDict payload: dict_id must be non-zero");
                    }
                    id
                } else {
                    0
                };
                let is_rep = read_exact_vec(stream, th.div_ceil(8)).location(loc!())?;
                let (plan, fallback_bg) = if dict_id != 0 {
                    let plan =
                        BandRepRowPlan::from_wire_bytes_dict_bounds(rect.w as usize, th, &is_rep)
                            .location(loc!())?;
                    (plan, None)
                } else {
                    let plan = BandRepRowPlan::from_wire_bytes(rect.w as usize, th, &is_rep)
                        .location(loc!())?;
                    let bg = if plan.needs_fallback_bg {
                        let mut bg = [0u8; 3];
                        stream.read_exact(&mut bg).location(loc!())?;
                        Some(bg)
                    } else {
                        None
                    };
                    (plan, bg)
                };
                let color = EncodedBytes::read_framed_range(
                    plan.min_stream_len,
                    plan.max_stream_len,
                    stream,
                )
                .location(loc!())?;
                let alpha = if tag.has_alpha() {
                    AlphaChannel::read_framed(pixels, stream).location(loc!())?
                } else {
                    AlphaChannel::Omitted
                };
                Ok(Self::BandRepRow {
                    dict_id,
                    is_rep,
                    fallback_bg,
                    color,
                    alpha,
                })
            },
            PayloadTag::StripRansOpaque | PayloadTag::StripRansAlpha => {
                if !is_valid_strip_rans_rect(rect) {
                    bail!("invalid StripRans tile dimensions {}x{}", rect.w, rect.h);
                }
                let data = read_bounded_vec(stream, max_strip_rans_bytes(rect)).location(loc!())?;
                if data.is_empty() {
                    bail!("empty StripRans payload");
                }
                let alpha = if tag.has_alpha() {
                    AlphaChannel::read_framed(pixels, stream).location(loc!())?
                } else {
                    AlphaChannel::Omitted
                };
                Ok(Self::StripRans { data, alpha })
            },
            PayloadTag::Split | PayloadTag::CacheHit => {
                bail!("invalid nested LeafPayload tag: {tag:?}")
            },
        }
    }

    fn read_framed<R: Read>(
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        let tag = read_tag(stream, "LeafPayload").location(loc!())?;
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
            Self::BandRepRow {
                dict_id,
                is_rep,
                fallback_bg,
                color,
                alpha,
            } => f
                .debug_struct("BandRepRow")
                .field("dict_id", dict_id)
                .field("is_rep_bytes", &is_rep.len())
                .field("fallback_bg", fallback_bg)
                .field("color", color)
                .field("alpha", alpha)
                .finish(),
            Self::StripRans { data, alpha } => f
                .debug_struct("StripRans")
                .field("bytes", &data.len())
                .field("alpha", alpha)
                .finish(),
        }
    }
}

impl TilePayload {
    /// Returns deduplicated non-zero session band-dictionary IDs referenced by
    /// this payload (`0..=MAX_SPLIT_SUBTILES` entries; `CacheHit` returns `0`).
    #[inline]
    pub(crate) fn referenced_dict_ids(&self) -> ([u32; MAX_SPLIT_SUBTILES], usize) {
        let mut ids = [0u32; MAX_SPLIT_SUBTILES];
        let mut n = 0usize;
        match self {
            Self::Leaf(LeafPayload::BandRepRow { dict_id, .. }) if *dict_id != 0 => {
                ids[0] = *dict_id;
                n = 1;
            },
            Self::Split(subs) => {
                for sub in subs {
                    if let LeafPayload::BandRepRow { dict_id, .. } = sub.payload
                        && dict_id != 0
                        && !ids[..n].contains(&dict_id)
                    {
                        ids[n] = dict_id;
                        n += 1;
                    }
                }
            },
            Self::Leaf(_) | Self::CacheHit(_) => {},
        }
        (ids, n)
    }

    pub(crate) fn payload_len(&self) -> usize {
        match self {
            Self::Leaf(leaf) => leaf.payload_len(),
            Self::Split(subs) => {
                1 + subs
                    .iter()
                    .map(|s| SUBTILE_RECT_WIRE_LEN + 1 + s.payload.payload_len())
                    .sum::<usize>()
            },
            Self::CacheHit(_) => 3,
        }
    }

    /// Deterministic compressed L2 byte charge shared identically by encoder
    /// and decoder for lockstep S3-FIFO accounting.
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
                assert!(
                    sub.rect.x >= origin_x && sub.rect.y >= origin_y,
                    "SubTile {:?} origin precedes parent ({origin_x}, {origin_y})",
                    sub.rect,
                );
                sub.rect.x -= origin_x;
                sub.rect.y -= origin_y;
            }
        }
    }

    /// Validates a non-`CacheHit` payload structurally in O(1) without
    /// decompressing, used when skipping pixel decode in `puts_only` mode.
    #[cfg_attr(not(feature = "decode"), allow(dead_code))]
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

    /// Writes a non-`CacheHit` [`TilePayload`] directly for external worker
    /// decoding without cloning `LeafPayload` buffers or emitting `tile_idx` /
    /// `CachePut` metadata. `Split` sub-tile rects are written relative to
    /// `rect`'s origin `(rect.x, rect.y)`.
    pub fn write_worker_framed<W: Write>(
        &self,
        rect: TileRect,
        has_alpha: bool,
        stream: &mut W,
    ) -> Result<()> {
        if matches!(self, Self::CacheHit(_)) {
            bail!("CacheHit payload cannot be framed as a worker decode job.");
        }
        let pixels = rect.checked_pixels().location(loc!())?;
        self.write_framed(rect, pixels, has_alpha, None, stream)
    }

    /// Reads a non-`CacheHit`, non-`CachePut` [`TilePayload`] framed by
    /// [`Self::write_worker_framed`] into coordinates relative to `rect`.
    pub fn read_worker_framed<R: Read>(
        rect: TileRect,
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        let pixels = rect.checked_pixels().location(loc!())?;
        let (cache_put, payload) = Self::read_framed(rect, pixels, has_alpha, stream)?;
        if cache_put.is_some() {
            bail!("Worker decode job payload must not carry CachePut metadata.");
        }
        if matches!(payload, Self::CacheHit(_)) {
            bail!("Worker decode job payload must not be CacheHit.");
        }
        Ok(payload)
    }

    fn write_framed<W: Write>(
        &self,
        rect: TileRect,
        pixels: usize,
        has_alpha: bool,
        cache_put: Option<CachePut>,
        stream: &mut W,
    ) -> Result<()> {
        if let Some(put) = cache_put {
            validate_cache_slot_id(put.slot_id).location(loc!())?;
        }
        match self {
            Self::Leaf(leaf) => {
                leaf.validate(rect, pixels, has_alpha).location(loc!())?;
                write_payload_tag(leaf.wire_tag(), cache_put, stream)?;
                leaf.write_body_framed(rect, pixels, stream)
            },
            Self::Split(sub_tiles) => {
                validate_split_rects(rect, sub_tiles).location(loc!())?;
                write_payload_tag(PayloadTag::Split, cache_put, stream)?;
                (sub_tiles.len() as u8)
                    .framed_write(stream)
                    .location(loc!())?;
                for sub in sub_tiles {
                    let sub_px = sub.rect.checked_pixels().location(loc!())?;
                    sub.rect
                        .write_relative_framed(rect, stream)
                        .location(loc!())?;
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
                write_fixed::<4, _>(stream, |cur| {
                    cur.put_u8(PayloadTag::CacheHit.into());
                    cur.put_uint(u64::from(packed), 3);
                })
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
        let tag: PayloadTag = decode_tag(raw_tag & !PAYLOAD_FLAGS_CACHE_PUT, "TilePayload")?;
        if tag == PayloadTag::CacheHit {
            if is_put {
                bail!("CacheHit payload cannot also carry CachePut flag");
            }
            let packed = read_u24(stream).location(loc!())?;
            let hit_ref = CacheHitRef::from_u24(packed).location(loc!())?;
            hit_ref.validate_for_rect(rect).location(loc!())?;
            return Ok((None, Self::CacheHit(hit_ref)));
        }
        let cache_put = if is_put {
            let slot_id = read_u24(stream).location(loc!())?;
            validate_cache_slot_id(slot_id).location(loc!())?;
            Some(CachePut {
                slot_id,
                admit_main,
            })
        } else {
            None
        };
        match tag {
            PayloadTag::Split => {
                if !is_splittable_rect(rect) {
                    bail!("unexpected Split payload on non-splittable tile {rect:?}");
                }
                let n_sub = usize::from(u8::framed_read(stream).location(loc!())?);
                if !(2..=MAX_SPLIT_SUBTILES).contains(&n_sub) {
                    bail!(
                        "invalid Split sub-tile count {n_sub}: expected 2..={MAX_SPLIT_SUBTILES}"
                    );
                }
                let mut sub_tiles = Vec::with_capacity(n_sub);
                let mut covered_area = 0u64;
                for _ in 0..n_sub {
                    let (sub_rect, sub_px) =
                        TileRect::read_relative_framed(rect, stream).location(loc!())?;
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
            },
            PayloadTag::CacheHit => unreachable!("CacheHit handled above"),
            leaf_tag => Ok((
                cache_put,
                Self::Leaf(
                    LeafPayload::read_framed_with_tag(leaf_tag, rect, pixels, has_alpha, stream)
                        .location(loc!())?,
                ),
            )),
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

#[inline]
fn tile_rect_at(tile_rects: &[TileRect], tile_idx: u32) -> Result<TileRect> {
    let Some(&rect) = tile_rects.get(tile_idx as usize) else {
        bail!(
            "tile_idx {tile_idx} out of bounds for {} tiles",
            tile_rects.len()
        );
    };
    Ok(rect)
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

    /// Writes a framed [`CompressedTile`] whose `tile_idx` indexes into
    /// `tile_rects`.
    pub fn write_framed<W: Write>(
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

    /// Reads a framed [`CompressedTile`] whose `tile_idx` indexes into
    /// `tile_rects`.
    pub fn read_framed<R: Read>(
        tile_rects: &[TileRect],
        has_alpha: bool,
        stream: &mut R,
    ) -> Result<Self> {
        let tile_idx = u32::framed_read(stream).location(loc!())?;
        let rect = tile_rect_at(tile_rects, tile_idx).location(loc!())?;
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

/// Per-tile stream marker framing items inside a `RawBuffer` tile stream.
#[derive(Debug, Copy, Clone, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
pub enum TileStreamMarker {
    /// The next item is a framed [`CompressedTile`].
    Tile = 0,
    /// An interleaved high-priority compressed `Object` payload precedes the
    /// next tile in the `RawBuffer` stream.
    InterleavedObject = 1,
    /// The server displaced this client mid-`RawBuffer` and is terminating the
    /// stream immediately.
    Displaced = 2,
}

impl Framed for TileStreamMarker {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u8::from(*self).framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        read_tag(stream, "tile stream marker")
    }
}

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
    /// The connection was displaced mid-frame and [`TileStreamMarker::Displaced`]
    /// was written and flushed.
    Displaced,
}

/// Completion outcome of [`CompressedTileStream::read_from_stream_with_interleave`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileStreamReadOutcome {
    /// All planned tiles were read and forwarded to `tiles_rx`.
    Completed,
    /// The peer terminated the stream early with [`TileStreamMarker::Displaced`].
    Displaced,
}

fn write_stream_tile<W: Write>(
    tile: &CompressedTile,
    tile_rects: &[TileRect],
    has_alpha: bool,
    stream: &mut W,
) -> Result<usize> {
    let rect = tile_rect_at(tile_rects, tile.tile_idx).location(loc!())?;
    TileStreamMarker::Tile
        .framed_write(stream)
        .location(loc!())?;
    tile.write_framed(rect, has_alpha, stream)
        .location(loc!())?;
    Ok(tile.compressed_len())
}

fn drain_high_and_flush<W, F>(stream: &mut W, drain_high: &mut F) -> Result<TileInterleaveAction>
where
    W: Write,
    F: FnMut(&mut W) -> Result<TileInterleaveAction>,
{
    let action = drain_high(stream).location(loc!())?;
    if action == TileInterleaveAction::FlushedObjects {
        stream.flush().location(loc!())?;
    }
    Ok(action)
}

fn finish_displaced<W: Write>(stream: &mut W) -> Result<TileStreamWriteOutcome> {
    TileStreamMarker::Displaced
        .framed_write(stream)
        .location(loc!())?;
    stream.flush().location(loc!())?;
    Ok(TileStreamWriteOutcome::Displaced)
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
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(notify_rx) = *high_notify
            && matches!(notify_rx.try_recv(), Err(TryRecvError::Disconnected))
        {
            *high_notify = None;
        }
        if drain_high_and_flush(stream, drain_high)? == TileInterleaveAction::Displaced {
            return Ok(None);
        }
        tiles
            .recv()
            .map(Some)
            .context(loc!(), "tile sender dropped before sending all tiles")
    }

    #[cfg(not(target_arch = "wasm32"))]
    loop {
        let Some(notify_rx) = *high_notify else {
            return tiles
                .recv()
                .map(Some)
                .context(loc!(), "tile sender dropped before sending all tiles");
        };
        match notify_rx.try_recv() {
            Ok(()) | Err(TryRecvError::Empty) => {},
            Err(TryRecvError::Disconnected) => {
                *high_notify = None;
                if drain_high_and_flush(stream, drain_high)? == TileInterleaveAction::Displaced {
                    return Ok(None);
                }
                continue;
            },
        }
        if drain_high_and_flush(stream, drain_high)? == TileInterleaveAction::Displaced {
            return Ok(None);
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
                if drain_high_and_flush(stream, drain_high)? == TileInterleaveAction::Displaced {
                    return Ok(None);
                }
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePaceOutcome {
    Continue,
    Displaced,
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
    /// immediately with [`TileStreamMarker::InterleavedObject`] or abort
    /// cleanly with [`TileStreamMarker::Displaced`] if the peer is displaced.
    pub fn framed_write_with_interleave<W, F>(
        self,
        stream: &mut W,
        high_notify: Option<&Receiver<()>>,
        drain_high: F,
    ) -> Result<TileStreamWriteOutcome>
    where
        W: Write,
        F: FnMut(&mut W) -> Result<TileInterleaveAction>,
    {
        self.framed_write_with_interleave_and_pace(
            stream,
            high_notify,
            drain_high,
            MAX_COALESCED_TILE_BYTES,
            |_, _, _, _| Ok(TilePaceOutcome::Continue),
        )
    }

    /// Streams `RawBufferHeader` followed by marker-framed tiles, coalescing up
    /// to `max_batch_bytes` per flush and invoking `on_batch_flushed` after
    /// each flushed tile batch (with `has_more` indicating whether more tiles
    /// remain) so WAN pacing can sleep between slices while still interleaving
    /// `High`-priority objects via `drain_high`.
    pub fn framed_write_with_interleave_and_pace<W, F, P>(
        self,
        stream: &mut W,
        mut high_notify: Option<&Receiver<()>>,
        mut drain_high: F,
        max_batch_bytes: usize,
        mut on_batch_flushed: P,
    ) -> Result<TileStreamWriteOutcome>
    where
        W: Write,
        F: FnMut(&mut W) -> Result<TileInterleaveAction>,
        P: FnMut(&mut W, usize, bool, &mut F) -> Result<TilePaceOutcome>,
    {
        let has_alpha = self.header.metadata.format == BufferFormat::Argb8888;
        self.header.framed_write(stream).location(loc!())?;
        stream.flush().location(loc!())?;

        let tile_rects = &self.header.tile_rects;
        let mut remaining = tile_rects.len();
        let mut total_compressed_size = 0;

        while remaining > 0 {
            if drain_high_and_flush(stream, &mut drain_high)? == TileInterleaveAction::Displaced {
                return finish_displaced(stream);
            }

            let tile = match self.tiles.try_recv() {
                Ok(tile) => tile,
                Err(TryRecvError::Disconnected) => {
                    bail!("tile sender dropped before sending all tiles");
                },
                Err(TryRecvError::Empty) => {
                    let Some(tile) = recv_tile_or_interleave(
                        &self.tiles,
                        stream,
                        &mut high_notify,
                        &mut drain_high,
                    )
                    .location(loc!())?
                    else {
                        return finish_displaced(stream);
                    };
                    if drain_high_and_flush(stream, &mut drain_high)?
                        == TileInterleaveAction::Displaced
                    {
                        return finish_displaced(stream);
                    }
                    tile
                },
            };

            let mut batch_bytes =
                write_stream_tile(&tile, tile_rects, has_alpha, stream).location(loc!())?;
            total_compressed_size += batch_bytes;
            remaining -= 1;

            while remaining > 0 && batch_bytes < max_batch_bytes {
                match drain_high_and_flush(stream, &mut drain_high)? {
                    TileInterleaveAction::None => {},
                    TileInterleaveAction::FlushedObjects => {
                        if batch_bytes > 0 {
                            if on_batch_flushed(stream, batch_bytes, true, &mut drain_high)
                                .location(loc!())?
                                == TilePaceOutcome::Displaced
                            {
                                return finish_displaced(stream);
                            }
                            batch_bytes = 0;
                        }
                    },
                    TileInterleaveAction::Displaced => return finish_displaced(stream),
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
            if batch_bytes > 0
                && on_batch_flushed(stream, batch_bytes, remaining > 0, &mut drain_high)
                    .location(loc!())?
                    == TilePaceOutcome::Displaced
            {
                return finish_displaced(stream);
            }
        }

        Ok(TileStreamWriteOutcome::Completed(total_compressed_size))
    }
}

/// Hard upper bound on cumulative compressed tile payload bytes accepted for a
/// single `RawBuffer` frame (`192 MiB`, well above 8K uncompressed RGBA).
pub const MAX_FRAME_WIRE_BYTES: usize = 192 * 1024 * 1024;

/// Bounded tile channel capacity between the wire stream reader and the decode
/// worker for a single `RawBuffer` frame.
pub const TILE_STREAM_CHANNEL_CAPACITY: usize = 512;

/// Maximum number of interleaved `MessageType::Object` messages allowed inside
/// a single `RawBuffer` tile stream (enforced on both sender and receiver).
pub const MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER: usize = 512;

/// Computes the cumulative compressed tile payload byte budget for a
/// `RawBuffer` frame of dimensions `width x height`.
pub fn max_frame_wire_bytes(width: i32, height: i32) -> usize {
    const FRAME_WIRE_OVERHEAD_BYTES: u64 = 4 * 1024 * 1024;
    let pixels = u64::try_from(width)
        .unwrap_or(0)
        .saturating_mul(u64::try_from(height).unwrap_or(0));
    let raw_bytes = pixels.saturating_mul(4);
    let budget = raw_bytes
        .saturating_mul(2)
        .saturating_add(FRAME_WIRE_OVERHEAD_BYTES);
    usize::try_from(budget)
        .unwrap_or(usize::MAX)
        .min(MAX_FRAME_WIRE_BYTES)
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
        on_interleaved_object: G,
    ) -> Result<TileStreamReadOutcome>
    where
        F: FnOnce(Self) -> Result<()>,
        G: FnMut(&mut R) -> Result<()>,
    {
        Self::read_from_stream_with_interleave_and_complete(
            stream,
            None,
            on_stream,
            on_interleaved_object,
            || {},
        )
    }

    /// Reads a `RawBuffer` stream and invokes `on_complete` immediately after
    /// reading the final tile (right before forwarding it on `tiles_tx`, or
    /// right before `on_stream` for zero-tile frames) so receive-completion
    /// timestamps exclude decode time.
    ///
    /// When `tile_channel_capacity` is `Some(cap)`, the internal tile channel
    /// is bounded to `cap` entries so a streaming producer thread backpressures
    /// against its consumer instead of buffering arbitrary tile counts in RAM.
    pub fn read_from_stream_with_interleave_and_complete<R: Read, F, G, C>(
        stream: &mut R,
        tile_channel_capacity: Option<usize>,
        on_stream: F,
        mut on_interleaved_object: G,
        on_complete: C,
    ) -> Result<TileStreamReadOutcome>
    where
        F: FnOnce(Self) -> Result<()>,
        G: FnMut(&mut R) -> Result<()>,
        C: FnOnce(),
    {
        let header = RawBufferHeader::framed_read(stream).location(loc!())?;
        let has_alpha = header.metadata.format == BufferFormat::Argb8888;
        let frame_wire_budget = max_frame_wire_bytes(header.metadata.width, header.metadata.height);
        let tile_rects = header.tile_rects.clone();
        let n_tiles = tile_rects.len();
        #[cfg(not(target_arch = "wasm32"))]
        let (tiles_tx, tiles_rx) = match tile_channel_capacity {
            Some(cap) => crossbeam_channel::bounded(cap),
            None => crossbeam_channel::unbounded(),
        };
        #[cfg(target_arch = "wasm32")]
        let (tiles_tx, tiles_rx) = {
            let _ = tile_channel_capacity;
            crate::channel::unbounded()
        };
        let mut on_complete = Some(on_complete);
        if n_tiles == 0
            && let Some(cb) = on_complete.take()
        {
            cb();
        }
        #[cfg(not(target_arch = "wasm32"))]
        on_stream(Self {
            header,
            tiles: tiles_rx,
        })
        .location(loc!())?;

        let forward_err = |err: anyhow::Error| -> anyhow::Error {
            _ = tiles_tx.try_send(Err(anyhow!("{err:#}")));
            err
        };

        let mut total_tile_wire_bytes = 0usize;
        let mut interleaved_objects = 0usize;

        for tile_idx in 0..n_tiles {
            let tile = loop {
                match TileStreamMarker::framed_read(stream)
                    .map_err(forward_err)
                    .location(loc!())?
                {
                    TileStreamMarker::Tile => {
                        let tile = CompressedTile::read_framed(&tile_rects, has_alpha, stream)
                            .map_err(forward_err)
                            .location(loc!())?;
                        total_tile_wire_bytes =
                            total_tile_wire_bytes.saturating_add(tile.compressed_len());
                        if total_tile_wire_bytes > frame_wire_budget {
                            return Err(forward_err(anyhow!(
                                "RawBuffer cumulative tile wire payload {total_tile_wire_bytes} exceeds frame budget {frame_wire_budget}."
                            )))
                            .location(loc!());
                        }
                        break tile;
                    },
                    TileStreamMarker::InterleavedObject => {
                        interleaved_objects += 1;
                        if interleaved_objects > MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER {
                            return Err(forward_err(anyhow!(
                                "RawBuffer interleaved object count {interleaved_objects} exceeds MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER ({MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER})."
                            )))
                            .location(loc!());
                        }
                        on_interleaved_object(stream)
                            .map_err(forward_err)
                            .location(loc!())?;
                    },
                    TileStreamMarker::Displaced => {
                        return Ok(TileStreamReadOutcome::Displaced);
                    },
                }
            };
            if tile_idx + 1 == n_tiles
                && let Some(cb) = on_complete.take()
            {
                cb();
            }
            // Drain remaining bounded `n_tiles` off `stream` even if the
            // consumer dropped `tiles_rx` early so unread tile bytes cannot
            // desynchronize the next `MessageType` on the socket.
            _ = tiles_tx.send(Ok(tile));
        }
        #[cfg(target_arch = "wasm32")]
        {
            drop(tiles_tx);
            on_stream(Self {
                header,
                tiles: tiles_rx,
            })
            .location(loc!())?;
        }
        Ok(TileStreamReadOutcome::Completed)
    }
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

/// Returns the serialized wire body byte length of a [`LeafPayload`] excluding
/// its 1-byte leaf discriminant tag.
#[inline]
pub const fn leaf_payload_wire_body_bytes(leaf: &LeafPayload) -> u64 {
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
        LeafPayload::BandRepRow {
            dict_id,
            is_rep,
            fallback_bg,
            color,
            alpha,
        } => {
            let dict_bytes: u64 = if *dict_id != 0 { 4 } else { 0 };
            let bg_bytes: u64 = if fallback_bg.is_some() { 3 } else { 0 };
            dict_bytes
                + is_rep.len() as u64
                + bg_bytes
                + encoded_bytes_wire_len(color)
                + alpha_channel_wire_len(alpha)
        },
        LeafPayload::StripRans { data, alpha } => {
            4 + data.len() as u64 + alpha_channel_wire_len(alpha)
        },
    }
}

/// Exact serialized wire byte length of `header` as written by
/// [`Framed::framed_write`].
#[inline]
pub fn header_wire_bytes(header: &RawBufferHeader) -> u64 {
    const RAW_BUFFER_HEADER_FIXED_BYTES: u64 = 42;
    const COPY_RECT_WIRE_BYTES: u64 = 24;
    const TILE_CACHE_CONFIG_WIRE_BYTES: u64 = 8;
    const CACHE_SEQ_WIRE_BYTES: u64 = 8;

    let copy_bytes = if header.copy_rects.is_empty() {
        0
    } else {
        1 + header.copy_rects.len() as u64 * COPY_RECT_WIRE_BYTES
    };
    let reset_bytes = if header.reset_tile_cache.is_some() {
        TILE_CACHE_CONFIG_WIRE_BYTES
    } else {
        0
    };
    let dict_ops_bytes = if header.dict_ops.is_empty() {
        0
    } else {
        1 + header
            .dict_ops
            .iter()
            .map(BandDictOp::wire_len)
            .sum::<u64>()
    };
    let cache_seq_bytes = if header.cache_seq != 0 {
        CACHE_SEQ_WIRE_BYTES
    } else {
        0
    };
    let tile_rect_bytes = TileRect::wire_len_for_frame(
        header.metadata.width.max(0) as u32,
        header.metadata.height.max(0) as u32,
    ) as u64;
    RAW_BUFFER_HEADER_FIXED_BYTES
        + copy_bytes
        + reset_bytes
        + dict_ops_bytes
        + cache_seq_bytes
        + header.tile_rects.len() as u64 * tile_rect_bytes
}

/// Exact serialized wire byte length of `tile` on a streamed `RawBuffer` frame
/// (including the 1-byte `TileStreamMarker::Tile` marker, 4-byte `tile_idx`, 1-byte
/// payload tag, optional 3-byte `CachePut` slot ID, and payload body).
#[inline]
pub fn tile_wire_bytes(tile: &CompressedTile) -> u64 {
    const STREAM_TILE_PREFIX_BYTES: u64 = 1 + 4 + 1;
    const CACHE_PUT_SLOT_BYTES: u64 = 3;

    let put_bytes = if tile.cache_put.is_some() {
        CACHE_PUT_SLOT_BYTES
    } else {
        0
    };
    let body_bytes = match &tile.payload {
        TilePayload::Leaf(leaf) => leaf_payload_wire_body_bytes(leaf),
        TilePayload::Split(subs) => {
            let mut sum = 1u64;
            for sub in subs {
                sum +=
                    SUBTILE_RECT_WIRE_LEN as u64 + 1 + leaf_payload_wire_body_bytes(&sub.payload);
            }
            sum
        },
        TilePayload::CacheHit(_) => 3,
    };
    STREAM_TILE_PREFIX_BYTES + put_bytes + body_bytes
}

/// Validates that every rect in `tile_rects` is non-empty, within
/// [`TILE_PIXELS`], strictly inside `[0, width) x [0, height)`, and pairwise
/// disjoint in `O(N log N)` time via a horizontal scanline sweep. Returns the
/// total number of pixels covered.
pub fn validate_tile_rects(tile_rects: &[TileRect], width: u32, height: u32) -> Result<u64> {
    let mut total_pixels = 0u64;
    for &rect in tile_rects {
        let px = rect.validate_in_bounds(width, height).location(loc!())?;
        total_pixels += px as u64;
    }
    if tile_rects.len() <= 1 {
        return Ok(total_pixels);
    }

    let mut sorted = tile_rects.to_vec();
    sorted.sort_unstable_by_key(|r| (r.y, r.x));

    let mut active_x: BTreeMap<u32, u32> = BTreeMap::new();
    let mut expire: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(sorted.len());

    for rect in sorted {
        let rx0 = rect.x;
        let rx1 = rect.x + rect.w;
        let ry1 = rect.y + rect.h;

        while let Some(&Reverse((y1, x0))) = expire.peek()
            && y1 <= rect.y
        {
            expire.pop();
            active_x.remove(&x0);
        }

        if let Some((&prev_x0, &prev_x1)) = active_x.range(..=rx0).next_back()
            && prev_x1 > rx0
        {
            bail!(
                "overlapping TileRect {rect:?} conflicts with active x-interval [{prev_x0}, {prev_x1})"
            );
        }
        if let Some((&next_x0, &next_x1)) = active_x.range(rx0..rx1).next() {
            bail!(
                "overlapping TileRect {rect:?} conflicts with active x-interval [{next_x0}, {next_x1})"
            );
        }

        active_x.insert(rx0, rx1);
        expire.push(Reverse((ry1, rx0)));
    }

    Ok(total_pixels)
}

/// Proof that a [`RawBufferHeader`] (or [`CompressedTiles`] layout) has passed
/// [`BufferMetadata::validate`], pixel byte-length overflow validation, and
/// [`validate_tile_rects`] pairwise-disjointness validation.
#[derive(Debug, Copy, Clone)]
pub struct ValidatedHeader<'a> {
    // Safety invariant: `metadata.validate()`, `total_pixels.checked_mul(4)`,
    // and `validate_tile_rects(tile_rects, width, height)` succeeded.
    metadata: BufferMetadata,
    reset_tile_cache: Option<TileCacheConfig>,
    dict_ops: &'a [BandDictOp],
    tile_rects: &'a [TileRect],
}

impl<'a> ValidatedHeader<'a> {
    pub(crate) fn from_tile_layout(
        metadata: BufferMetadata,
        tile_rects: &'a [TileRect],
    ) -> Result<Self> {
        let total_pixels = metadata.validate().location(loc!())?;
        total_pixels
            .checked_mul(4)
            .context(loc!(), "pixel count overflow")?;
        validate_tile_rects(tile_rects, metadata.width as u32, metadata.height as u32)
            .location(loc!())?;
        Ok(Self {
            metadata,
            reset_tile_cache: None,
            dict_ops: &[],
            tile_rects,
        })
    }

    #[inline]
    pub(crate) const fn metadata(&self) -> BufferMetadata {
        self.metadata
    }

    #[inline]
    pub(crate) const fn reset_tile_cache(&self) -> Option<TileCacheConfig> {
        self.reset_tile_cache
    }

    #[inline]
    pub(crate) const fn dict_ops(&self) -> &'a [BandDictOp] {
        self.dict_ops
    }

    #[inline]
    pub(crate) const fn tile_rects(&self) -> &'a [TileRect] {
        self.tile_rects
    }
}

/// Validates metadata, tile-count bounds, cache reset config, band-dictionary
/// operations, copy-rect geometry, and tile-rect coverage for a
/// [`RawBufferHeader`], returning a [`ValidatedHeader`] proof token.
pub fn validate_raw_buffer_header(header: &RawBufferHeader) -> Result<ValidatedHeader<'_>> {
    let total_pixels = header.metadata.validate().location(loc!())?;
    total_pixels
        .checked_mul(4)
        .context(loc!(), "pixel count overflow")?;
    let width = header.metadata.width as u32;
    let height = header.metadata.height as u32;
    let max_tiles = (u64::from(width) * u64::from(height)).min(MAX_FRAME_TILES as u64);
    if header.tile_rects.len() as u64 > max_tiles {
        bail!(
            "header tile_rects len {} exceeds maximum {max_tiles} for {width}x{height}",
            header.tile_rects.len(),
        );
    }
    if let Some(cfg) = header.reset_tile_cache {
        cfg.validate().location(loc!())?;
    }
    if header.dict_ops.len() > MAX_HEADER_BAND_DICT_OPS {
        bail!(
            "header dict_ops len {} exceeds maximum {MAX_HEADER_BAND_DICT_OPS}",
            header.dict_ops.len()
        );
    }
    for op in &header.dict_ops {
        op.validate().location(loc!())?;
    }
    if !header.copy_rects.is_empty() {
        if !header.incremental {
            bail!("non-incremental frame cannot carry CopyRects");
        }
        validate_copy_rects(&header.copy_rects, width, height).location(loc!())?;
    }
    let covered_pixels = validate_tile_rects(&header.tile_rects, width, height).location(loc!())?;
    if !header.incremental && covered_pixels != u64::from(width) * u64::from(height) {
        bail!("non-incremental frame covers {covered_pixels} pixels, expected {width}x{height}",);
    }
    Ok(ValidatedHeader {
        metadata: header.metadata,
        reset_tile_cache: header.reset_tile_cache,
        dict_ops: &header.dict_ops,
        tile_rects: &header.tile_rects,
    })
}

/// Returns the exact serialized byte length of a [`RawBufferHeader`] starting
/// at `buf[0]` without allocating, or `Ok(None)` when `buf` is incomplete.
/// Rejects invalid flags, dimensions, or count bounds immediately.
pub fn peek_raw_buffer_header_len(buf: &[u8]) -> Result<Option<usize>> {
    if buf.len() < RAW_BUFFER_HEADER_LEN {
        return Ok(None);
    }
    let mut cur = &buf[..RAW_BUFFER_HEADER_LEN];
    let prefix = FrameHeaderPrefix::get_from(&mut cur).location(loc!())?;
    let flags = cur.get_u8();
    if (flags & !HEADER_FLAGS_VALID) != 0 {
        bail!("invalid RawBufferHeader flags: {flags}");
    }
    if (flags & HEADER_FLAG_COPY_RECTS) != 0 && (flags & HEADER_FLAG_INCREMENTAL) == 0 {
        bail!("invalid RawBufferHeader flags: {flags} (CopyRects require incremental)");
    }
    let n_tiles = cur.get_u32() as usize;
    let width_u32 = prefix.metadata.width as u32;
    let height_u32 = prefix.metadata.height as u32;
    validate_tile_count(n_tiles, width_u32, height_u32).location(loc!())?;

    let mut pos = RAW_BUFFER_HEADER_LEN;
    if (flags & HEADER_FLAG_COPY_RECTS) != 0 {
        let Some(&count_u8) = buf.get(pos) else {
            return Ok(None);
        };
        let count = usize::from(count_u8);
        if count == 0 || count > MAX_COPY_RECTS {
            bail!("invalid copy_rects count {count}: expected 1..={MAX_COPY_RECTS}");
        }
        pos += 1 + count * COPY_RECT_LEN;
        if buf.len() < pos {
            return Ok(None);
        }
    }
    if (flags & HEADER_FLAG_RESET_TILE_CACHE) != 0 {
        pos += TileCacheConfig::WIRE_LEN;
        if buf.len() < pos {
            return Ok(None);
        }
    }
    if (flags & HEADER_FLAG_BAND_DICT_OPS) != 0 {
        let Some(&n_ops_u8) = buf.get(pos) else {
            return Ok(None);
        };
        let n_ops = usize::from(n_ops_u8);
        if n_ops == 0 || n_ops > MAX_HEADER_BAND_DICT_OPS {
            bail!("invalid BandDictOp count {n_ops}: expected 1..={MAX_HEADER_BAND_DICT_OPS}");
        }
        pos += 1;
        for _ in 0..n_ops {
            let Some(&raw_tag) = buf.get(pos) else {
                return Ok(None);
            };
            let tag: BandDictOpTag = decode_tag(raw_tag, "BandDictOp")?;
            pos += 1;
            match tag {
                BandDictOpTag::DefineRaw | BandDictOpTag::DefineFull => {
                    let Some(meta_bytes) = buf.get(pos..).and_then(|s| s.first_chunk::<8>()) else {
                        return Ok(None);
                    };
                    let dict_id = u32::from_be_bytes([
                        meta_bytes[0],
                        meta_bytes[1],
                        meta_bytes[2],
                        meta_bytes[3],
                    ]);
                    if dict_id == 0 {
                        bail!(
                            "Invalid BandDictOp::Define dict_id 0 (reserved for stateless mode)."
                        );
                    }
                    BandDictMeta {
                        dict_bg: [meta_bytes[4], meta_bytes[5], meta_bytes[6]],
                        dict_pad_h: meta_bytes[7],
                    }
                    .validate()
                    .location(loc!())?;
                    pos += 8;
                    let Some(next) =
                        peek_encoded_bytes_range_len(buf, pos, 1, MAX_BAND_DICT_RAW_BYTES)?
                    else {
                        return Ok(None);
                    };
                    pos = next;
                },
                BandDictOpTag::Retire => {
                    let Some(dict_id) = peek_u32(buf, pos) else {
                        return Ok(None);
                    };
                    if dict_id == 0 {
                        bail!("Invalid BandDictOp::Retire dict_id 0.");
                    }
                    pos += 4;
                },
            }
        }
    }
    if (flags & HEADER_FLAG_CACHE_SEQ) != 0 {
        let Some(seq_bytes) = buf.get(pos..).and_then(|s| s.first_chunk::<8>()) else {
            return Ok(None);
        };
        if u64::from_be_bytes(*seq_bytes) == 0 {
            bail!("invalid RawBufferHeader cache_seq: 0 with HEADER_FLAG_CACHE_SEQ set");
        }
        pos += 8;
    }
    let tile_bytes = n_tiles
        .checked_mul(TileRect::wire_len_for_frame(width_u32, height_u32))
        .context(loc!(), "RawBufferHeader tile_rects byte length overflow")?;
    let total = pos
        .checked_add(tile_bytes)
        .context(loc!(), "RawBufferHeader byte length overflow")?;
    if buf.len() < total {
        Ok(None)
    } else {
        Ok(Some(total))
    }
}

#[inline]
fn peek_u24(buf: &[u8], pos: usize) -> Option<u32> {
    let bytes = buf.get(pos..)?.first_chunk::<3>()?;
    Some(u32::from_be_bytes([0, bytes[0], bytes[1], bytes[2]]))
}

#[inline]
fn peek_u32(buf: &[u8], pos: usize) -> Option<u32> {
    let bytes = buf.get(pos..)?.first_chunk::<4>()?;
    Some(u32::from_be_bytes(*bytes))
}

fn peek_encoded_bytes_len(
    buf: &[u8],
    pos: usize,
    expected_uncompressed_len: usize,
) -> Result<Option<usize>> {
    let Some(&raw_tag) = buf.get(pos) else {
        return Ok(None);
    };
    let tag: CompressionTag = decode_tag(raw_tag, "EncodedBytes")?;
    let Some(len_u32) = peek_u32(buf, pos + 1) else {
        return Ok(None);
    };
    let len = len_u32 as usize;
    match tag {
        CompressionTag::Uncompressed => {
            validate_exact_len(len, expected_uncompressed_len, "uncompressed payload")?;
        },
        CompressionTag::Zstd => {
            validate_zstd_len(len, expected_uncompressed_len, "zstd payload")?;
        },
    }
    let end = pos
        .checked_add(5)
        .and_then(|p| p.checked_add(len))
        .context(loc!(), "EncodedBytes byte length overflow")?;
    if buf.len() < end {
        Ok(None)
    } else {
        Ok(Some(end))
    }
}

fn peek_encoded_bytes_range_len(
    buf: &[u8],
    pos: usize,
    min_uncompressed_len: usize,
    max_uncompressed_len: usize,
) -> Result<Option<usize>> {
    let Some(&raw_tag) = buf.get(pos) else {
        return Ok(None);
    };
    let tag: CompressionTag = decode_tag(raw_tag, "EncodedBytes")?;
    let Some(len_u32) = peek_u32(buf, pos + 1) else {
        return Ok(None);
    };
    let len = len_u32 as usize;
    match tag {
        CompressionTag::Uncompressed => {
            if !(min_uncompressed_len..=max_uncompressed_len).contains(&len) {
                bail!(
                    "uncompressed payload len {len} outside {min_uncompressed_len}..={max_uncompressed_len}"
                );
            }
        },
        CompressionTag::Zstd => {
            if len == 0 {
                bail!("empty zstd payload");
            }
            validate_zstd_len(len, max_uncompressed_len, "zstd payload")?;
        },
    }
    let end = pos
        .checked_add(5)
        .and_then(|p| p.checked_add(len))
        .context(loc!(), "EncodedBytes byte length overflow")?;
    if buf.len() < end {
        Ok(None)
    } else {
        Ok(Some(end))
    }
}

fn peek_alpha_channel_len(buf: &[u8], pos: usize, expected_pixels: usize) -> Result<Option<usize>> {
    let Some(&raw_tag) = buf.get(pos) else {
        return Ok(None);
    };
    let tag: AlphaChannelTag = decode_tag(raw_tag, "AlphaChannel")?;
    match tag {
        AlphaChannelTag::Constant => {
            if buf.len() < pos + 2 {
                Ok(None)
            } else {
                Ok(Some(pos + 2))
            }
        },
        AlphaChannelTag::Uncompressed => {
            let Some(len_u32) = peek_u32(buf, pos + 1) else {
                return Ok(None);
            };
            let len = len_u32 as usize;
            validate_exact_len(len, expected_pixels, "uncompressed alpha")?;
            let end = pos
                .checked_add(5)
                .and_then(|p| p.checked_add(len))
                .context(loc!(), "AlphaChannel byte length overflow")?;
            if buf.len() < end {
                Ok(None)
            } else {
                Ok(Some(end))
            }
        },
        AlphaChannelTag::Zstd => {
            let Some(len_u32) = peek_u32(buf, pos + 1) else {
                return Ok(None);
            };
            let len = len_u32 as usize;
            validate_zstd_len(len, expected_pixels, "zstd alpha")?;
            let end = pos
                .checked_add(5)
                .and_then(|p| p.checked_add(len))
                .context(loc!(), "AlphaChannel byte length overflow")?;
            if buf.len() < end {
                Ok(None)
            } else {
                Ok(Some(end))
            }
        },
    }
}

fn peek_leaf_body_len(
    buf: &[u8],
    mut pos: usize,
    tag: PayloadTag,
    rect: TileRect,
    pixels: usize,
    has_alpha: bool,
) -> Result<Option<usize>> {
    if tag.has_alpha() && !has_alpha {
        bail!("unexpected translucent {tag:?} payload on Xrgb8888 buffer");
    }
    match tag {
        PayloadTag::SolidOpaque => {
            if buf.len() < pos + 3 {
                Ok(None)
            } else {
                Ok(Some(pos + 3))
            }
        },
        PayloadTag::SolidAlpha => {
            if buf.len() < pos + 4 {
                Ok(None)
            } else {
                Ok(Some(pos + 4))
            }
        },
        PayloadTag::PaletteOpaque | PayloadTag::PaletteAlpha => {
            let Some(&n_colors_minus_2) = buf.get(pos) else {
                return Ok(None);
            };
            if n_colors_minus_2 > 254 {
                bail!("invalid palette count tag: {n_colors_minus_2}");
            }
            let n_colors = usize::from(n_colors_minus_2) + 2;
            let entry_bytes = if tag.has_alpha() { 4 } else { 3 };
            pos += 1 + n_colors * entry_bytes;
            if buf.len() < pos {
                return Ok(None);
            }
            let expected_len = packed_palette_indices_len(pixels, n_colors);
            peek_encoded_bytes_len(buf, pos, expected_len)
        },
        PayloadTag::AosOpaque | PayloadTag::AosAlpha => {
            pos += (rect.h as usize).div_ceil(4);
            if buf.len() < pos {
                return Ok(None);
            }
            let Some(next) = peek_encoded_bytes_len(buf, pos, pixels * 3)? else {
                return Ok(None);
            };
            pos = next;
            if tag.has_alpha() {
                peek_alpha_channel_len(buf, pos, pixels)
            } else {
                Ok(Some(pos))
            }
        },
        PayloadTag::JpegOpaque | PayloadTag::JpegAlpha => {
            let Some(&q) = buf.get(pos) else {
                return Ok(None);
            };
            JpegQuality::new(q).location(loc!())?;
            let Some(len_u32) = peek_u32(buf, pos + 1) else {
                return Ok(None);
            };
            let len = len_u32 as usize;
            let max_bytes = max_jpeg_bytes(pixels);
            if len == 0 || len > max_bytes {
                bail!("invalid JPEG payload len {len} (expected 1..={max_bytes})");
            }
            pos = pos
                .checked_add(5)
                .and_then(|p| p.checked_add(len))
                .context(loc!(), "JPEG payload byte length overflow")?;
            if buf.len() < pos {
                return Ok(None);
            }
            if tag.has_alpha() {
                peek_alpha_channel_len(buf, pos, pixels)
            } else {
                Ok(Some(pos))
            }
        },
        PayloadTag::BandRepRowOpaque
        | PayloadTag::BandRepRowAlpha
        | PayloadTag::BandRepRowDictOpaque
        | PayloadTag::BandRepRowDictAlpha => {
            let th = rect.h as usize;
            if th > TILE_H {
                bail!("BandRepRow tile height {th} exceeds TILE_H ({TILE_H})");
            }
            let dict_id = if tag.has_band_dict() {
                let Some(id) = peek_u32(buf, pos) else {
                    return Ok(None);
                };
                if id == 0 {
                    bail!("invalid BandRepRowDict payload: dict_id must be non-zero");
                }
                pos += 4;
                id
            } else {
                0
            };
            let is_rep_len = th.div_ceil(8);
            let Some(is_rep) = buf.get(pos..pos + is_rep_len) else {
                return Ok(None);
            };
            pos += is_rep_len;
            let plan = if dict_id != 0 {
                BandRepRowPlan::from_wire_bytes_dict_bounds(rect.w as usize, th, is_rep)
                    .location(loc!())?
            } else {
                let plan = BandRepRowPlan::from_wire_bytes(rect.w as usize, th, is_rep)
                    .location(loc!())?;
                if plan.needs_fallback_bg {
                    pos += 3;
                    if buf.len() < pos {
                        return Ok(None);
                    }
                }
                plan
            };
            let Some(next) =
                peek_encoded_bytes_range_len(buf, pos, plan.min_stream_len, plan.max_stream_len)?
            else {
                return Ok(None);
            };
            pos = next;
            if tag.has_alpha() {
                peek_alpha_channel_len(buf, pos, pixels)
            } else {
                Ok(Some(pos))
            }
        },
        PayloadTag::StripRansOpaque | PayloadTag::StripRansAlpha => {
            if !is_valid_strip_rans_rect(rect) {
                bail!("invalid StripRans tile dimensions {}x{}", rect.w, rect.h);
            }
            let Some(len_u32) = peek_u32(buf, pos) else {
                return Ok(None);
            };
            let len = len_u32 as usize;
            let max_bytes = max_strip_rans_bytes(rect);
            if len == 0 || len > max_bytes {
                bail!("invalid StripRans payload len {len} (expected 1..={max_bytes})");
            }
            pos = pos
                .checked_add(4)
                .and_then(|p| p.checked_add(len))
                .context(loc!(), "StripRans payload byte length overflow")?;
            if buf.len() < pos {
                return Ok(None);
            }
            if tag.has_alpha() {
                peek_alpha_channel_len(buf, pos, pixels)
            } else {
                Ok(Some(pos))
            }
        },
        PayloadTag::Split | PayloadTag::CacheHit => {
            bail!("invalid nested LeafPayload tag: {tag:?}")
        },
    }
}

/// Returns the exact serialized byte length of a framed [`CompressedTile`]
/// starting at `buf[0]` (immediately after [`TileStreamMarker::Tile`]) without
/// allocating, or `Ok(None)` when `buf` does not yet hold the complete tile.
/// Rejects invalid `tile_idx`, tags, and payload length bounds immediately.
pub fn peek_compressed_tile_len(
    buf: &[u8],
    tile_rects: &[TileRect],
    has_alpha: bool,
) -> Result<Option<usize>> {
    let Some(tile_idx) = peek_u32(buf, 0) else {
        return Ok(None);
    };
    let rect = tile_rect_at(tile_rects, tile_idx).location(loc!())?;
    let pixels = rect.checked_pixels().location(loc!())?;
    let Some(&raw_tag) = buf.get(4) else {
        return Ok(None);
    };
    let is_put = (raw_tag & PAYLOAD_FLAG_CACHE_PUT) != 0;
    let admit_main = (raw_tag & PAYLOAD_FLAG_CACHE_PUT_MAIN) != 0;
    if admit_main && !is_put {
        bail!("invalid TilePayload tag {raw_tag:#04x}: CACHE_PUT_MAIN without CACHE_PUT");
    }
    let tag: PayloadTag = decode_tag(raw_tag & !PAYLOAD_FLAGS_CACHE_PUT, "TilePayload")?;
    let mut pos = 5usize;
    if tag == PayloadTag::CacheHit {
        if is_put {
            bail!("CacheHit payload cannot also carry CachePut flag");
        }
        let Some(packed) = peek_u24(buf, pos) else {
            return Ok(None);
        };
        let hit_ref = CacheHitRef::from_u24(packed).location(loc!())?;
        hit_ref.validate_for_rect(rect).location(loc!())?;
        return Ok(Some(pos + 3));
    }
    if is_put {
        let Some(slot_id) = peek_u24(buf, pos) else {
            return Ok(None);
        };
        validate_cache_slot_id(slot_id).location(loc!())?;
        pos += 3;
    }
    match tag {
        PayloadTag::Split => {
            if !is_splittable_rect(rect) {
                bail!("unexpected Split payload on non-splittable tile {rect:?}");
            }
            let Some(&n_sub_u8) = buf.get(pos) else {
                return Ok(None);
            };
            let n_sub = usize::from(n_sub_u8);
            if !(2..=MAX_SPLIT_SUBTILES).contains(&n_sub) {
                bail!("invalid Split sub-tile count {n_sub}: expected 2..={MAX_SPLIT_SUBTILES}");
            }
            pos += 1;
            for _ in 0..n_sub {
                if buf.len() < pos + SUBTILE_RECT_WIRE_LEN + 1 {
                    return Ok(None);
                }
                let dx = u32::from(buf[pos]);
                let dy = u32::from(buf[pos + 1]);
                let sub_w = u32::from(buf[pos + 2]) + 1;
                let sub_h = u32::from(buf[pos + 3]) + 1;
                let sub_rect = TileRect {
                    x: rect
                        .x
                        .checked_add(dx)
                        .context(loc!(), "SubTile x overflow")?,
                    y: rect
                        .y
                        .checked_add(dy)
                        .context(loc!(), "SubTile y overflow")?,
                    w: sub_w,
                    h: sub_h,
                };
                let sub_px = sub_rect.checked_pixels().location(loc!())?;
                let sub_tag: PayloadTag =
                    decode_tag(buf[pos + SUBTILE_RECT_WIRE_LEN], "LeafPayload")?;
                pos += SUBTILE_RECT_WIRE_LEN + 1;
                let Some(next) =
                    peek_leaf_body_len(buf, pos, sub_tag, sub_rect, sub_px, has_alpha)?
                else {
                    return Ok(None);
                };
                pos = next;
            }
            Ok(Some(pos))
        },
        PayloadTag::CacheHit => unreachable!("CacheHit handled above"),
        leaf_tag => peek_leaf_body_len(buf, pos, leaf_tag, rect, pixels, has_alpha),
    }
}

/// Returns a 64-byte-aligned row stride (in bytes) for `width_px` 4-byte
/// pixels so odd window widths satisfy non-temporal `vmovntdq` row alignment.
#[inline]
pub fn padded_stride_bytes(width_px: usize) -> Option<usize> {
    width_px.checked_mul(4)?.checked_next_multiple_of(64)
}

/// Returns the local `wl_shm` row stride (bytes) for a validated
/// [`BufferMetadata`], preferring [`padded_stride_bytes`] whenever
/// `height * padded_stride` fits within the signed 32-bit `wl_shm` buffer limit
/// (`i32::MAX - 63`), and falling back to `metadata.stride` otherwise.
#[inline]
pub fn padded_shm_stride(metadata: BufferMetadata) -> i32 {
    const MAX_SHM_BUFFER_BYTES: usize = (i32::MAX - 63) as usize;
    if metadata.width <= 0 || metadata.height <= 0 {
        return metadata.stride;
    }
    let width = metadata.width as usize;
    let height = metadata.height as usize;
    if let Some(padded) = padded_stride_bytes(width)
        && let Ok(padded_i32) = i32::try_from(padded)
        && let Some(bytes) = height.checked_mul(padded)
        && bytes <= MAX_SHM_BUFFER_BYTES
    {
        padded_i32
    } else {
        metadata.stride
    }
}

pub struct ValidatedTileStream {
    // Safety invariant: `stream.header` passed `validate_raw_buffer_header` in
    // `ValidatedTileStream::new` and is never exposed mutably afterwards.
    stream: CompressedTileStream,
}

impl ValidatedTileStream {
    pub fn new(stream: CompressedTileStream) -> Result<Self> {
        validate_raw_buffer_header(&stream.header).location(loc!())?;
        Ok(Self { stream })
    }

    pub fn header(&self) -> &RawBufferHeader {
        &self.stream.header
    }

    #[inline]
    pub(crate) fn validated_header(&self) -> ValidatedHeader<'_> {
        ValidatedHeader {
            metadata: self.stream.header.metadata,
            reset_tile_cache: self.stream.header.reset_tile_cache,
            dict_ops: &self.stream.header.dict_ops,
            tile_rects: &self.stream.header.tile_rects,
        }
    }

    #[inline]
    pub(crate) fn tiles(&self) -> &Receiver<Result<CompressedTile>> {
        &self.stream.tiles
    }

    pub fn metadata(&self) -> BufferMetadata {
        self.stream.header.metadata
    }

    pub fn copy_rects(&self) -> &[CopyRect] {
        &self.stream.header.copy_rects
    }

    pub fn incremental_tile_rects(&self) -> Option<&[TileRect]> {
        self.stream
            .header
            .incremental
            .then_some(self.stream.header.tile_rects.as_slice())
    }
}

/// Codec or cache source that produced a decoded tile or split sub-tile,
/// recorded when the opt-in debug overlay is enabled.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileOverlayKind {
    Solid,
    Palette,
    AosZstd,
    BandRepRow,
    BandRepRowDict,
    StripRans,
    Jpeg,
    Av1,
    CacheHit,
}

/// Frame-space rectangle and codec classification for one decoded tile or
/// split sub-tile, used by the opt-in debug overlay.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct TileOverlaySpan {
    pub rect: TileRect,
    pub kind: TileOverlayKind,
}

/// Splits a 2D base tile (`w <= TILE_W`, `h <= TILE_H`) into 1..=4 clipped
/// `128x128` quadrants in raster order.
#[inline]
pub(crate) fn tile_quadrants(rect: TileRect) -> ([TileRect; 4], usize) {
    assert!(rect.w <= TILE_W as u32 && rect.h <= TILE_H as u32);
    let mut out = [rect; 4];
    let mut n = 0;
    let sub_w = SUBTILE_W as u32;
    let sub_h = SUBTILE_H as u32;
    let mut dy = 0u32;
    while dy < rect.h {
        let h = (rect.h - dy).min(sub_h);
        let mut dx = 0u32;
        while dx < rect.w {
            let w = (rect.w - dx).min(sub_w);
            out[n] = TileRect {
                x: rect.x + dx,
                y: rect.y + dy,
                w,
                h,
            };
            n += 1;
            dx += w;
        }
        dy += h;
    }
    (out, n)
}

#[cfg(kani)]
#[path = "format_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "format_tests.rs"]
mod tests;

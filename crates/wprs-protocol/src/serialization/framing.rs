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

use std::fmt;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::num::NonZeroU8;

use bytes::Buf;
use bytes::BufMut;
#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::Receiver;
use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
use rkyv::bytecheck;
use rkyv::rancor;
use rkyv::util::AlignedVec;
#[cfg(target_arch = "wasm32")]
use speshka::channel::Receiver;
pub use speshka::format::AlphaChannel;
pub use speshka::format::BandDictKind;
pub use speshka::format::BandDictMeta;
pub use speshka::format::BandDictOp;
pub use speshka::format::BufferFormat;
pub use speshka::format::BufferMetadata;
pub use speshka::format::CacheHitRef;
pub use speshka::format::CacheHitRegion;
pub use speshka::format::CachePut;
pub use speshka::format::CompressedTile;
pub use speshka::format::CompressedTileStream;
pub use speshka::format::CompressedTiles;
pub use speshka::format::CompressionMode;
pub use speshka::format::CompressionTag;
pub use speshka::format::CopyRect;
pub use speshka::format::DEFAULT_JPEG_QUALITY;
pub use speshka::format::DEFAULT_TILE_CACHE_L1_BYTES;
pub use speshka::format::DEFAULT_TILE_CACHE_L1_MIB;
pub use speshka::format::DEFAULT_TILE_CACHE_L2_BYTES;
pub use speshka::format::DEFAULT_TILE_CACHE_L2_MIB;
pub use speshka::format::EncodedBytes;
pub use speshka::format::FrameHeaderPrefix;
pub use speshka::format::Framed;
pub use speshka::format::JpegQuality;
pub use speshka::format::JpegSubsamp;
pub use speshka::format::L2_SLOT_OVERHEAD_BYTES;
pub use speshka::format::LeafPayload;
pub use speshka::format::MAX_BAND_DICT_PAD_H;
pub use speshka::format::MAX_BAND_DICT_RAW_BYTES;
pub use speshka::format::MAX_CLIENT_LIVE_BAND_DICTS;
pub use speshka::format::MAX_COPY_RECTS;
pub use speshka::format::MAX_FRAME_CACHE_PUTS;
pub use speshka::format::MAX_FRAME_TILES;
pub use speshka::format::MAX_FRAME_WIRE_BYTES;
pub use speshka::format::MAX_HEADER_BAND_DICT_OPS;
pub use speshka::format::MAX_INTERLEAVED_OBJECTS_PER_RAW_BUFFER;
pub use speshka::format::MAX_JPEG_QUALITY;
pub use speshka::format::MAX_OBJECT_UNCOMPRESSED_BYTES;
pub use speshka::format::MAX_TILE_CACHE_L1_BYTES;
pub use speshka::format::MAX_TILE_CACHE_L1_MIB;
pub use speshka::format::MAX_TILE_CACHE_L2_BYTES;
pub use speshka::format::MAX_TILE_CACHE_L2_MIB;
pub use speshka::format::MAX_TILE_CACHE_SLOTS;
pub use speshka::format::MAX_WIRE_TILE_CACHE_SLOTS;
pub use speshka::format::MIN_JPEG_QUALITY;
pub use speshka::format::RawBufferHeader;
pub use speshka::format::RowBand;
pub use speshka::format::SUBTILE_H;
pub use speshka::format::SUBTILE_RECT_WIRE_LEN;
pub use speshka::format::SUBTILE_W;
pub use speshka::format::StreamingCompressedTiles;
pub use speshka::format::SubTile;
pub use speshka::format::TILE_H;
pub use speshka::format::TILE_PIXELS;
pub use speshka::format::TILE_STREAM_CHANNEL_CAPACITY;
pub use speshka::format::TILE_W;
pub use speshka::format::TileCacheConfig;
pub use speshka::format::TileInterleaveAction;
pub use speshka::format::TilePaceOutcome;
pub use speshka::format::TilePayload;
pub use speshka::format::TileRect;
pub use speshka::format::TileStreamMarker;
pub use speshka::format::TileStreamReadOutcome;
pub use speshka::format::TileStreamWriteOutcome;
use speshka::format::decode_tag;
pub use speshka::format::packed_palette_indices_len;
pub use speshka::format::peek_compressed_tile_len;
pub use speshka::format::peek_raw_buffer_header_len;
use speshka::format::read_exact_vec_capped;
use speshka::format::read_fixed;
pub use speshka::format::validate_copy_rects;
use speshka::format::write_fixed;
use static_assertions::const_assert;
use static_assertions::const_assert_eq;

use crate::prelude::*;
use crate::serialization::ClientId;
pub use crate::serialization::wayland::VideoCodec;
pub use crate::serialization::wayland::VideoColorSpace;
use crate::serialization::wayland::WlSurfaceId;
use crate::zstd_codec::ObjectCompressorBackend;
use crate::zstd_codec::ObjectDecompressorBackend;

const_assert!(mem::size_of::<usize>() >= mem::size_of::<u32>());

/// Protocol-ID extension helpers on [`RawBufferHeader`].
pub trait RawBufferHeaderExt {
    fn client_id(&self) -> ClientId;
    fn surface_id(&self) -> WlSurfaceId;
}

impl RawBufferHeaderExt for RawBufferHeader {
    #[inline]
    fn client_id(&self) -> ClientId {
        ClientId(self.client)
    }

    #[inline]
    fn surface_id(&self) -> WlSurfaceId {
        WlSurfaceId(self.surface)
    }
}

fn jpeg_quality_non_zero(quality: &JpegQuality) -> NonZeroU8 {
    quality.into_non_zero()
}

/// `rkyv` remote wrapper for [`JpegQuality`] enforcing `1..=100` during
/// `bytecheck` validation on untrusted wire streams.
#[derive(Archive, Deserialize, Serialize)]
#[rkyv(
    remote = JpegQuality,
    archived = ArchivedJpegQuality,
    resolver = JpegQualityResolver
)]
#[rkyv(bytecheck(verify))]
pub struct JpegQualityRemote(#[rkyv(getter = jpeg_quality_non_zero)] NonZeroU8);

const_assert_eq!(mem::size_of::<ArchivedJpegQuality>(), 1);

impl From<JpegQualityRemote> for JpegQuality {
    #[inline]
    fn from(remote: JpegQualityRemote) -> Self {
        Self::new_checked(remote.0.get())
            .expect("JpegQualityRemote value verified in MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY")
    }
}

#[derive(Debug)]
struct InvalidJpegQualityError(u8);

impl fmt::Display for InvalidJpegQualityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid JPEG quality {}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}",
            self.0
        )
    }
}

impl std::error::Error for InvalidJpegQualityError {}

// SAFETY:
// Operation: `rkyv::bytecheck::Verify<C>` for `ArchivedJpegQuality`.
// Contract from `bytecheck::Verify`: `verify` must return `Ok(())` only if all
// invariants of `ArchivedJpegQuality` hold, without assuming those invariants
// before checking them.
// Evidence: `ArchivedJpegQuality` wraps a single `NonZeroU8` whose non-zero
// invariant was already checked by the derived `CheckBytes` impl before
// `verify` runs. `verify` checks `MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY` and
// rejects any out-of-range byte (`> 100`) with `C::Error`.
unsafe impl<C> bytecheck::Verify<C> for ArchivedJpegQuality
where
    C: rancor::Fallible + ?Sized,
    C::Error: rancor::Source,
{
    fn verify(&self, _context: &mut C) -> std::result::Result<(), C::Error> {
        let value = self.0.get();
        if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&value) {
            rancor::fail!(InvalidJpegQualityError(value));
        }
        Ok(())
    }
}

/// `rkyv` remote wrapper for [`JpegSubsamp`].
#[derive(Archive, Deserialize, Serialize)]
#[rkyv(
    remote = JpegSubsamp,
    archived = ArchivedJpegSubsamp,
    resolver = JpegSubsampResolver
)]
pub enum JpegSubsampRemote {
    Sub444,
    Sub422,
    Sub420,
}

impl From<JpegSubsampRemote> for JpegSubsamp {
    #[inline]
    fn from(remote: JpegSubsampRemote) -> Self {
        match remote {
            JpegSubsampRemote::Sub444 => Self::Sub444,
            JpegSubsampRemote::Sub422 => Self::Sub422,
            JpegSubsampRemote::Sub420 => Self::Sub420,
        }
    }
}

/// `rkyv` remote wrapper for [`CompressionMode`].
#[derive(Archive, Deserialize, Serialize)]
#[rkyv(
    remote = CompressionMode,
    archived = ArchivedCompressionMode,
    resolver = CompressionModeResolver
)]
pub enum CompressionModeRemote {
    Lossless,
    Hybrid {
        #[rkyv(with = JpegQualityRemote)]
        quality: JpegQuality,
        #[rkyv(with = JpegSubsampRemote)]
        subsamp: JpegSubsamp,
    },
    Video,
}

impl From<CompressionModeRemote> for CompressionMode {
    #[inline]
    fn from(remote: CompressionModeRemote) -> Self {
        match remote {
            CompressionModeRemote::Lossless => Self::Lossless,
            CompressionModeRemote::Hybrid { quality, subsamp } => Self::Hybrid { quality, subsamp },
            CompressionModeRemote::Video => Self::Video,
        }
    }
}

/// `rkyv` remote wrapper for [`TileCacheConfig`].
#[derive(Archive, Deserialize, Serialize)]
#[rkyv(
    remote = TileCacheConfig,
    archived = ArchivedTileCacheConfig,
    resolver = TileCacheConfigResolver
)]
pub struct TileCacheConfigRemote {
    pub l2_budget_bytes: u32,
    pub max_slots: u32,
}

impl From<TileCacheConfigRemote> for TileCacheConfig {
    #[inline]
    fn from(remote: TileCacheConfigRemote) -> Self {
        Self {
            l2_budget_bytes: remote.l2_budget_bytes,
            max_slots: remote.max_slots,
        }
    }
}

/// `rkyv` remote wrapper for [`BufferFormat`].
#[derive(Archive, Deserialize, Serialize)]
#[rkyv(
    remote = BufferFormat,
    archived = ArchivedBufferFormat,
    resolver = BufferFormatResolver
)]
pub enum BufferFormatRemote {
    Argb8888,
    Xrgb8888,
}

impl From<BufferFormatRemote> for BufferFormat {
    #[inline]
    fn from(remote: BufferFormatRemote) -> Self {
        match remote {
            BufferFormatRemote::Argb8888 => Self::Argb8888,
            BufferFormatRemote::Xrgb8888 => Self::Xrgb8888,
        }
    }
}

/// `rkyv` remote wrapper for [`BufferMetadata`].
#[derive(Archive, Deserialize, Serialize)]
#[rkyv(
    remote = BufferMetadata,
    archived = ArchivedBufferMetadata,
    resolver = BufferMetadataResolver
)]
pub struct BufferMetadataRemote {
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    #[rkyv(with = BufferFormatRemote)]
    pub format: BufferFormat,
}

impl From<BufferMetadataRemote> for BufferMetadata {
    #[inline]
    fn from(remote: BufferMetadataRemote) -> Self {
        Self {
            width: remote.width,
            height: remote.height,
            stride: remote.stride,
            format: remote.format,
        }
    }
}

/// `serde` support for [`JpegQuality`] (serializes as a plain `u8` and
/// validates `1..=100` on deserialization).
pub mod serde_jpeg_quality {
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serializer;
    use speshka::format::JpegQuality;

    pub fn serialize<S: Serializer>(
        value: &JpegQuality,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_u8(value.get())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<JpegQuality, D::Error> {
        let value = u8::deserialize(deserializer)?;
        JpegQuality::new(value).map_err(serde::de::Error::custom)
    }
}

/// `serde` support for [`Option<JpegQuality>`] preserving RON `IMPLICIT_SOME`
/// behavior.
pub mod serde_opt_jpeg_quality {
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serialize;
    use serde::Serializer;
    use speshka::format::JpegQuality;

    struct Wrap(JpegQuality);

    impl Serialize for Wrap {
        fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
            super::serde_jpeg_quality::serialize(&self.0, serializer)
        }
    }

    impl<'de> Deserialize<'de> for Wrap {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            super::serde_jpeg_quality::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        value: &Option<JpegQuality>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.map(Wrap).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<JpegQuality>, D::Error> {
        Option::<Wrap>::deserialize(deserializer).map(|opt| opt.map(|w| w.0))
    }
}

/// `serde` support for [`JpegSubsamp`].
pub mod serde_jpeg_subsamp {
    use serde::Deserializer;
    use serde::Serializer;
    use speshka::format::JpegSubsamp;

    #[derive(serde_derive::Deserialize, serde_derive::Serialize)]
    #[serde(remote = "JpegSubsamp")]
    enum JpegSubsampDef {
        Sub444,
        Sub422,
        Sub420,
    }

    pub fn serialize<S: Serializer>(
        value: &JpegSubsamp,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        JpegSubsampDef::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<JpegSubsamp, D::Error> {
        JpegSubsampDef::deserialize(deserializer)
    }
}

/// `serde` support for [`Option<JpegSubsamp>`] preserving RON `IMPLICIT_SOME`
/// behavior.
pub mod serde_opt_jpeg_subsamp {
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serialize;
    use serde::Serializer;
    use speshka::format::JpegSubsamp;

    struct Wrap(JpegSubsamp);

    impl Serialize for Wrap {
        fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
            super::serde_jpeg_subsamp::serialize(&self.0, serializer)
        }
    }

    impl<'de> Deserialize<'de> for Wrap {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            super::serde_jpeg_subsamp::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        value: &Option<JpegSubsamp>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.map(Wrap).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<JpegSubsamp>, D::Error> {
        Option::<Wrap>::deserialize(deserializer).map(|opt| opt.map(|w| w.0))
    }
}

/// `serde` support for [`CompressionMode`].
pub mod serde_compression_mode {
    use serde::Deserializer;
    use serde::Serializer;
    use speshka::format::CompressionMode;
    use speshka::format::JpegQuality;
    use speshka::format::JpegSubsamp;

    #[derive(serde_derive::Deserialize, serde_derive::Serialize)]
    #[serde(remote = "CompressionMode")]
    enum CompressionModeDef {
        Lossless,
        Hybrid {
            #[serde(with = "super::serde_jpeg_quality")]
            quality: JpegQuality,
            #[serde(with = "super::serde_jpeg_subsamp")]
            subsamp: JpegSubsamp,
        },
        Video,
    }

    pub fn serialize<S: Serializer>(
        value: &CompressionMode,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        CompressionModeDef::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<CompressionMode, D::Error> {
        CompressionModeDef::deserialize(deserializer)
    }
}

/// Hard upper bound on compressed zstd object payload size (12.25 MiB; strictly
/// greater than `zstd_safe::compress_bound(MAX_OBJECT_UNCOMPRESSED_BYTES)`).
pub const MAX_OBJECT_COMPRESSED_BYTES: usize = MAX_OBJECT_UNCOMPRESSED_BYTES + 256 * 1024;

/// High-water capacity cap for reusable object serialization, compression, and
/// decompression scratch buffers (`256 KiB` retains `<= 64 KiB` clipboard
/// chunks without reallocating while releasing oversized buffers so idle RSS
/// does not stay inflated after large objects like `ToplevelIcon`).
pub const MAX_RETAINED_OBJECT_BUF_BYTES: usize = 256 * 1024;

/// Initial capacity restored when shrinking an oversized [`ObjectDecompressor`]
/// aligned output buffer.
const INITIAL_OBJECT_OUTPUT_BUF_BYTES: usize = 64 * 1024;

const_assert!(MAX_OBJECT_COMPRESSED_BYTES <= u32::MAX as usize);
const_assert!(INITIAL_OBJECT_OUTPUT_BUF_BYTES <= MAX_RETAINED_OBJECT_BUF_BYTES);

/// Maximum payload size sent uncompressed by [`ObjectCompressor`] and accepted
/// on raw frames (`CompressionTag::Uncompressed`) by [`ObjectDecompressor`]
/// (wire-format contract; ~1 Gbps breakeven for serial level-1 object framing).
const MAX_RAW_OBJECT_BYTES: usize = 4096;

const_assert!(MAX_RAW_OBJECT_BYTES <= MAX_OBJECT_UNCOMPRESSED_BYTES);

fn trim_scratch_vec(buf: &mut Vec<u8>) {
    if buf.capacity() > MAX_RETAINED_OBJECT_BUF_BYTES {
        drop(mem::take(buf));
    }
}

pub struct ObjectCompressor {
    compressor: ObjectCompressorBackend,
    zstd_scratch: Vec<u8>,
}

impl ObjectCompressor {
    pub fn new(compression_level: i32) -> Result<Self> {
        Ok(Self {
            compressor: ObjectCompressorBackend::new(compression_level).location(loc!())?,
            zstd_scratch: Vec::new(),
        })
    }

    pub fn write_framed<W: Write>(&mut self, data: &[u8], stream: &mut W) -> Result<usize> {
        if data.len() > MAX_OBJECT_UNCOMPRESSED_BYTES {
            bail!(
                "Framed object length {} exceeds MAX_OBJECT_UNCOMPRESSED_BYTES ({MAX_OBJECT_UNCOMPRESSED_BYTES}).",
                data.len()
            );
        }
        let uncompressed_len = data.len() as u32;
        if data.len() > MAX_RAW_OBJECT_BYTES {
            let res = (|| -> Result<usize> {
                let compressed_len = self
                    .compressor
                    .compress(data, &mut self.zstd_scratch)
                    .location(loc!())?;
                if compressed_len > MAX_OBJECT_COMPRESSED_BYTES {
                    bail!(
                        "Compressed object length {compressed_len} exceeds MAX_OBJECT_COMPRESSED_BYTES ({MAX_OBJECT_COMPRESSED_BYTES})."
                    );
                }
                let compressed_u32 = compressed_len as u32;
                write_fixed::<9, _>(stream, |cur| {
                    cur.put_u32(uncompressed_len);
                    cur.put_u8(CompressionTag::Zstd.into());
                    cur.put_u32(compressed_u32);
                })
                .location(loc!())?;
                stream
                    .write_all(&self.zstd_scratch[..compressed_len])
                    .location(loc!())?;
                Ok(compressed_len)
            })();
            trim_scratch_vec(&mut self.zstd_scratch);
            res
        } else {
            write_fixed::<5, _>(stream, |cur| {
                cur.put_u32(uncompressed_len);
                cur.put_u8(CompressionTag::Uncompressed.into());
            })
            .location(loc!())?;
            stream.write_all(data).location(loc!())?;
            Ok(data.len())
        }
    }
}

/// Returns the exact byte length of a framed `MessageType::Object` or
/// `TileStreamMarker::InterleavedObject` payload starting at `buf[0]` without
/// allocating, or `Ok(None)` when `buf` is incomplete. Rejects invalid
/// compression tags and size bounds immediately.
pub fn peek_object_payload_len(buf: &[u8]) -> Result<Option<usize>> {
    let Some(prefix) = buf.first_chunk::<5>() else {
        return Ok(None);
    };
    let uncompressed_size =
        u32::from_be_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]) as usize;
    let tag: CompressionTag = decode_tag(prefix[4], "object compression")?;
    match tag {
        CompressionTag::Uncompressed => {
            if uncompressed_size > MAX_RAW_OBJECT_BYTES {
                bail!(
                    "uncompressed object length {uncompressed_size} exceeds MAX_RAW_OBJECT_BYTES ({MAX_RAW_OBJECT_BYTES})"
                );
            }
            let total = 5 + uncompressed_size;
            Ok((buf.len() >= total).then_some(total))
        },
        CompressionTag::Zstd => {
            if uncompressed_size > MAX_OBJECT_UNCOMPRESSED_BYTES {
                bail!(
                    "Compressed object uncompressed length {uncompressed_size} exceeds MAX_OBJECT_UNCOMPRESSED_BYTES ({MAX_OBJECT_UNCOMPRESSED_BYTES})."
                );
            }
            let Some(len_bytes) = buf.get(5..).and_then(|s| s.first_chunk::<4>()) else {
                return Ok(None);
            };
            let compressed_len = u32::from_be_bytes(*len_bytes) as usize;
            if compressed_len > MAX_OBJECT_COMPRESSED_BYTES {
                bail!(
                    "Compressed object length {compressed_len} exceeds MAX_OBJECT_COMPRESSED_BYTES ({MAX_OBJECT_COMPRESSED_BYTES})."
                );
            }
            let total = 9 + compressed_len;
            Ok((buf.len() >= total).then_some(total))
        },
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

fn trim_aligned_output(buf: &mut AlignedVec) {
    if buf.capacity() > MAX_RETAINED_OBJECT_BUF_BYTES {
        *buf = AlignedVec::with_capacity(INITIAL_OBJECT_OUTPUT_BUF_BYTES);
    }
}

pub struct ObjectDecompressor {
    decompressor: ObjectDecompressorBackend,
    compressed_scratch: Vec<u8>,
    output_buf: AlignedVec,
}

impl ObjectDecompressor {
    pub fn new() -> Result<Self> {
        Ok(Self {
            decompressor: ObjectDecompressorBackend::new().location(loc!())?,
            compressed_scratch: Vec::new(),
            output_buf: AlignedVec::with_capacity(INITIAL_OBJECT_OUTPUT_BUF_BYTES),
        })
    }

    #[instrument(skip_all, level = "debug")]
    pub fn read_framed_with<R: Read, T>(
        &mut self,
        stream: &mut R,
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let (uncompressed_size, tag) = read_fixed::<5, _, _>(stream, |cur| {
            let size = cur.get_u32() as usize;
            let tag = decode_tag(cur.get_u8(), "object compression")?;
            Ok((size, tag))
        })
        .location(loc!())?;

        let res = (|| -> Result<T> {
            let output_slice: &[u8] = match tag {
                CompressionTag::Zstd => {
                    if uncompressed_size > MAX_OBJECT_UNCOMPRESSED_BYTES {
                        bail!(
                            "Compressed object uncompressed length {uncompressed_size} exceeds MAX_OBJECT_UNCOMPRESSED_BYTES ({MAX_OBJECT_UNCOMPRESSED_BYTES})."
                        );
                    }
                    let compressed_len = usize::framed_read(stream).location(loc!())?;
                    if compressed_len > MAX_OBJECT_COMPRESSED_BYTES {
                        bail!(
                            "Compressed object length {compressed_len} exceeds MAX_OBJECT_COMPRESSED_BYTES ({MAX_OBJECT_COMPRESSED_BYTES})."
                        );
                    }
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
                    let frame_size = self
                        .decompressor
                        .frame_content_size(&self.compressed_scratch);
                    if frame_size != Some(uncompressed_size as u64) {
                        bail!(
                            "zstd frame content size {frame_size:?} does not match header uncompressed_size {uncompressed_size}"
                        );
                    }
                    let out = grow_output(&mut self.output_buf, uncompressed_size);
                    // Backend enforces decoded length == `frameContentSize` (validated above).
                    self.decompressor
                        .decompress_exact(&self.compressed_scratch, out)
                        .location(loc!())?;
                    out
                },
                CompressionTag::Uncompressed => {
                    if uncompressed_size > MAX_RAW_OBJECT_BYTES {
                        bail!(
                            "uncompressed object length {uncompressed_size} exceeds MAX_RAW_OBJECT_BYTES ({MAX_RAW_OBJECT_BYTES})"
                        );
                    }
                    let out = grow_output(&mut self.output_buf, uncompressed_size);
                    stream.read_exact(out).location(loc!())?;
                    out
                },
            };

            f(output_slice)
        })();

        trim_scratch_vec(&mut self.compressed_scratch);
        trim_aligned_output(&mut self.output_buf);
        res
    }

    /// Decodes a single framed object from an exact in-memory slice `wire_body`
    /// without an extra compressed-buffer copy and invokes `f` on the aligned
    /// uncompressed payload bytes.
    pub fn read_framed_slice_with<T>(
        &mut self,
        wire_body: &[u8],
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let Some(prefix) = wire_body.first_chunk::<5>() else {
            bail!(
                "Truncated framed object header: expected >= 5 bytes, got {}.",
                wire_body.len()
            );
        };
        let uncompressed_size =
            u32::from_be_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]) as usize;
        let tag: CompressionTag = decode_tag(prefix[4], "object compression")?;

        let res = (|| -> Result<T> {
            let output_slice: &[u8] = match tag {
                CompressionTag::Zstd => {
                    if uncompressed_size > MAX_OBJECT_UNCOMPRESSED_BYTES {
                        bail!(
                            "Compressed object uncompressed length {uncompressed_size} exceeds MAX_OBJECT_UNCOMPRESSED_BYTES ({MAX_OBJECT_UNCOMPRESSED_BYTES})."
                        );
                    }
                    let Some(len_bytes) = wire_body.get(5..).and_then(|s| s.first_chunk::<4>())
                    else {
                        bail!("Truncated compressed object length header.");
                    };
                    let compressed_len = u32::from_be_bytes(*len_bytes) as usize;
                    if compressed_len > MAX_OBJECT_COMPRESSED_BYTES {
                        bail!(
                            "Compressed object length {compressed_len} exceeds MAX_OBJECT_COMPRESSED_BYTES ({MAX_OBJECT_COMPRESSED_BYTES})."
                        );
                    }
                    let expected_total = 9 + compressed_len;
                    if wire_body.len() != expected_total {
                        bail!(
                            "Compressed object slice length {} does not match framed length {expected_total}.",
                            wire_body.len()
                        );
                    }
                    let compressed = &wire_body[9..];
                    let frame_size = self.decompressor.frame_content_size(compressed);
                    if frame_size != Some(uncompressed_size as u64) {
                        bail!(
                            "zstd frame content size {frame_size:?} does not match header uncompressed_size {uncompressed_size}"
                        );
                    }
                    let out = grow_output(&mut self.output_buf, uncompressed_size);
                    self.decompressor
                        .decompress_exact(compressed, out)
                        .location(loc!())?;
                    out
                },
                CompressionTag::Uncompressed => {
                    if uncompressed_size > MAX_RAW_OBJECT_BYTES {
                        bail!(
                            "uncompressed object length {uncompressed_size} exceeds MAX_RAW_OBJECT_BYTES ({MAX_RAW_OBJECT_BYTES})"
                        );
                    }
                    let expected_total = 5 + uncompressed_size;
                    if wire_body.len() != expected_total {
                        bail!(
                            "Uncompressed object slice length {} does not match framed length {expected_total}.",
                            wire_body.len()
                        );
                    }
                    let out = grow_output(&mut self.output_buf, uncompressed_size);
                    out.copy_from_slice(&wire_body[5..]);
                    out
                },
            };

            f(output_slice)
        })();

        trim_aligned_output(&mut self.output_buf);
        res
    }
}

/// Fixed big-endian byte length of a [`VideoFrame`] wire header.
pub const VIDEO_FRAME_HEADER_LEN: usize = 76;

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
    /// Destination sub-rectangle origin X in native display buffer pixels.
    pub dst_x: u32,
    /// Destination sub-rectangle origin Y in native display buffer pixels.
    pub dst_y: u32,
    /// Destination sub-rectangle width in native display buffer pixels.
    pub dst_width: u32,
    /// Destination sub-rectangle height in native display buffer pixels.
    pub dst_height: u32,
    pub encoded_width: u32,
    pub encoded_height: u32,
    pub is_keyframe: bool,
    /// Server monotonic capture timestamp in microseconds (`0` when unset).
    pub capture_ts_us: u64,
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
            .field("dst_x", &self.dst_x)
            .field("dst_y", &self.dst_y)
            .field("dst_width", &self.dst_width)
            .field("dst_height", &self.dst_height)
            .field("encoded_width", &self.encoded_width)
            .field("encoded_height", &self.encoded_height)
            .field("is_keyframe", &self.is_keyframe)
            .field("capture_ts_us", &self.capture_ts_us)
            .field("payload_len", &self.payload.len())
            .finish()
    }
}

impl VideoFrame {
    fn validate_dst_encoded_and_payload(
        display_w: u32,
        display_h: u32,
        dst_x: u32,
        dst_y: u32,
        dst_width: u32,
        dst_height: u32,
        encoded_width: u32,
        encoded_height: u32,
        payload_len: usize,
    ) -> Result<()> {
        if dst_width == 0 || dst_height == 0 {
            bail!("Invalid VideoFrame destination dimensions: {dst_width}x{dst_height}.");
        }
        if !dst_x
            .checked_add(dst_width)
            .is_some_and(|x2| x2 <= display_w)
            || !dst_y
                .checked_add(dst_height)
                .is_some_and(|y2| y2 <= display_h)
        {
            bail!(
                "VideoFrame destination rect ({dst_x}, {dst_y})+{dst_width}x{dst_height} exceeds display dimensions {display_w}x{display_h}."
            );
        }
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
        if encoded_width > dst_width || encoded_height > dst_height {
            bail!(
                "VideoFrame encoded dimensions {encoded_width}x{encoded_height} exceed destination dimensions {dst_width}x{dst_height}."
            );
        }
        if payload_len == 0 || payload_len > MAX_VIDEO_FRAME_PAYLOAD_BYTES {
            bail!(
                "Invalid VideoFrame payload length {payload_len}: expected 1..={MAX_VIDEO_FRAME_PAYLOAD_BYTES}."
            );
        }
        Ok(())
    }

    /// Returns the destination rectangle in native display buffer coordinates.
    #[inline]
    pub const fn dst_rect(&self) -> TileRect {
        TileRect {
            x: self.dst_x,
            y: self.dst_y,
            w: self.dst_width,
            h: self.dst_height,
        }
    }

    /// Returns `true` when this video frame covers the entire display surface.
    #[inline]
    pub const fn is_full_surface(&self) -> bool {
        self.metadata.width > 0
            && self.metadata.height > 0
            && self.dst_x == 0
            && self.dst_y == 0
            && self.dst_width == self.metadata.width as u32
            && self.dst_height == self.metadata.height as u32
    }

    /// Validates all header dimensions, metadata bounds, and payload size.
    pub fn validate(&self) -> Result<()> {
        self.metadata.validate().location(loc!())?;
        Self::validate_dst_encoded_and_payload(
            self.metadata.width as u32,
            self.metadata.height as u32,
            self.dst_x,
            self.dst_y,
            self.dst_width,
            self.dst_height,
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

    pub(crate) fn write_header<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.validate().location(loc!())?;
        let payload_len = u32::try_from(self.payload.len())
            .context(loc!(), "VideoFrame payload length exceeds u32")?;
        let flags = if self.is_keyframe {
            VIDEO_FRAME_FLAG_KEYFRAME
        } else {
            0
        };

        write_fixed::<VIDEO_FRAME_HEADER_LEN, _>(stream, |cur| {
            FrameHeaderPrefix::put(
                self.frame_seq,
                self.client.0,
                self.surface.0,
                self.metadata,
                cur,
            );
            cur.put_u8(self.codec.into());
            cur.put_u8(self.color_space.into());
            cur.put_u8(flags);
            cur.put_u32(self.dst_x);
            cur.put_u32(self.dst_y);
            cur.put_u32(self.dst_width);
            cur.put_u32(self.dst_height);
            cur.put_u32(self.encoded_width);
            cur.put_u32(self.encoded_height);
            cur.put_u64(self.capture_ts_us);
            cur.put_u32(payload_len);
        })
        .location(loc!())
    }
}

impl Framed for VideoFrame {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.write_header(stream).location(loc!())?;
        stream.write_all(&self.payload).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let (mut frame, payload_len) = read_fixed::<VIDEO_FRAME_HEADER_LEN, _, _>(stream, |cur| {
            let prefix = FrameHeaderPrefix::get_from(cur).location(loc!())?;
            let codec = decode_tag(cur.get_u8(), "VideoCodec")?;
            let color_space = decode_tag(cur.get_u8(), "VideoColorSpace")?;
            let flags = cur.get_u8();
            if (flags & !VIDEO_FRAME_FLAG_KEYFRAME) != 0 {
                bail!("Invalid VideoFrame flags byte: 0x{flags:02x}.");
            }
            let dst_x = cur.get_u32();
            let dst_y = cur.get_u32();
            let dst_width = cur.get_u32();
            let dst_height = cur.get_u32();
            let encoded_width = cur.get_u32();
            let encoded_height = cur.get_u32();
            let capture_ts_us = cur.get_u64();
            let payload_len = cur.get_u32() as usize;
            Self::validate_dst_encoded_and_payload(
                prefix.metadata.width as u32,
                prefix.metadata.height as u32,
                dst_x,
                dst_y,
                dst_width,
                dst_height,
                encoded_width,
                encoded_height,
                payload_len,
            )
            .location(loc!())?;
            Ok((
                Self {
                    frame_seq: prefix.frame_seq,
                    client: ClientId(prefix.client),
                    surface: WlSurfaceId(prefix.surface),
                    metadata: prefix.metadata,
                    codec,
                    color_space,
                    dst_x,
                    dst_y,
                    dst_width,
                    dst_height,
                    encoded_width,
                    encoded_height,
                    is_keyframe: (flags & VIDEO_FRAME_FLAG_KEYFRAME) != 0,
                    capture_ts_us,
                    payload: Vec::new(),
                },
                payload_len,
            ))
        })
        .location(loc!())?;
        frame.payload = read_exact_vec_capped(stream, payload_len).location(loc!())?;
        Ok(frame)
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

#[cfg(kani)]
#[path = "framing_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "framing_tests.rs"]
mod tests;

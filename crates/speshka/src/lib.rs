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

//! Standalone 2D tiled desktop pixel codec (`speshka`).
//!
//! Exposes both:
//! - A simple standalone `&[u8]` / `&mut [u8]` batch and `Write` / `Read`
//!   streaming API (`Encoder`, `Decoder`, [`FrameSpec`], [`EncodeOptions`],
//!   [`DecodeResult`]) for standalone consumers; and
//! - Low-level zero-copy streaming, [`buffer_pointer::BufferPointer`],
//!   [`filtering::ShadowBuffer`], [`filtering::ServerTileCache`], and
//!   [`filtering::ClientTileCache`] primitives for compositor pipelines.

#![cfg_attr(
    not(all(feature = "encode", feature = "decode", feature = "jpeg")),
    allow(dead_code)
)]
#![cfg_attr(kani, recursion_limit = "256")]

pub mod buffer_pointer;
#[cfg(target_arch = "wasm32")]
pub mod channel;
pub mod codec;
pub mod filtering;
pub mod format;
pub(crate) mod prelude;
#[cfg(feature = "pure-rust-decode")]
mod pure_rust_decode;
pub mod sharding_compression;
pub mod vec4u8;
pub mod zstd_alloc;

#[cfg(feature = "decode")]
pub use codec::Decoder;
#[cfg(feature = "encode")]
pub use codec::Encoder;
pub use filtering::detected_simd_tier;
pub use format::AlphaChannel;
pub use format::BufferFormat;
pub use format::BufferMetadata;
pub use format::CacheHitRef;
pub use format::CacheHitRegion;
pub use format::CachePut;
pub use format::CompressedTile;
pub use format::CompressedTileStream;
pub use format::CompressedTiles;
pub use format::CompressionMode;
pub use format::CopyRect;
pub use format::DamageRect;
pub use format::DecodeResult;
pub use format::EncodeOptions;
pub use format::EncodedBytes;
pub use format::FrameSpec;
pub use format::Framed;
pub use format::JpegQuality;
pub use format::JpegSubsamp;
pub use format::LeafPayload;
pub use format::RawBufferHeader;
pub use format::RowBand;
pub use format::StreamingCompressedTiles;
pub use format::SubTile;
pub use format::TileCacheConfig;
pub use format::TileInterleaveAction;
pub use format::TilePayload;
pub use format::TileRect;
pub use format::TileStreamMarker;
pub use format::TileStreamReadOutcome;
pub use format::TileStreamWriteOutcome;
pub use format::ValidatedHeader;
pub use sharding_compression::WorkerPool;
pub use sharding_compression::default_worker_count;

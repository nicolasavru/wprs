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

//! High-level standalone batch (`&[u8]` / `&mut [u8]`) and streaming
//! (`Write` / `Read`) codec facade for `speshka`.

#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use std::io::Read;
#[cfg(feature = "encode")]
use std::io::Write;
#[cfg(any(feature = "encode", feature = "decode", feature = "pure-rust-decode"))]
use std::num::NonZeroUsize;
#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "encode", feature = "decode", feature = "pure-rust-decode")
))]
use std::thread;

#[cfg(feature = "encode")]
use crate::buffer_pointer::BufferPointer;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::filtering::ClientTileCache;
#[cfg(feature = "encode")]
use crate::filtering::IncrementalSnapshotOutcome;
#[cfg(feature = "encode")]
use crate::filtering::LastCopyRects;
#[cfg(feature = "encode")]
use crate::filtering::ServerTileCache;
#[cfg(feature = "encode")]
use crate::filtering::ShadowBuffer;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::filtering::ValidatedTileStream;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::filtering::apply_copy_rects_in_place_parallel;
#[cfg(feature = "encode")]
use crate::filtering::compute_partial_row_bands;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::filtering::decompress_and_unfilter_streaming_with_stride;
#[cfg(feature = "encode")]
use crate::filtering::encode_prepared_frame;
#[cfg(feature = "encode")]
use crate::filtering::finalize_full_frame;
#[cfg(feature = "encode")]
use crate::filtering::finalize_incremental_frame;
#[cfg(feature = "encode")]
use crate::filtering::snapshot_full_frame;
#[cfg(feature = "encode")]
use crate::filtering::snapshot_incremental_frame;
#[cfg(feature = "encode")]
use crate::format::BufferMetadata;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::format::CompressedTileStream;
#[cfg(all(feature = "encode", not(feature = "jpeg")))]
use crate::format::CompressionMode;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::format::DecodeResult;
#[cfg(feature = "encode")]
use crate::format::EncodeOptions;
#[cfg(feature = "encode")]
use crate::format::FrameSpec;
#[cfg(feature = "encode")]
use crate::format::RawBufferHeader;
#[cfg(feature = "encode")]
use crate::format::StreamingCompressedTiles;
#[cfg(any(feature = "encode", feature = "decode", feature = "pure-rust-decode"))]
use crate::format::TileCacheConfig;
#[cfg(any(feature = "encode", feature = "decode", feature = "pure-rust-decode"))]
use crate::prelude::*;
#[cfg(feature = "encode")]
use crate::sharding_compression::ShardingCompressor;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
use crate::sharding_compression::ShardingDecompressor;

/// Stateful standalone `speshka` encoder supporting both batch (`&[u8] -> Vec<u8>`)
/// and streaming (`&[u8] -> impl Write`) frame encoding with automatic
/// incremental diffing, scroll detection, and optional S3-FIFO tile caching.
#[cfg(feature = "encode")]
pub struct Encoder {
    compressor: ShardingCompressor,
    shadow: ShadowBuffer,
    shadow_meta: Option<BufferMetadata>,
    last_copy_rects: LastCopyRects,
    tile_cache: Option<ServerTileCache>,
    cache_seq: u64,
}

#[cfg(feature = "encode")]
impl Encoder {
    /// Creates an encoder with `workers` compression threads and tile caching disabled.
    pub fn new(workers: NonZeroUsize) -> Result<Self> {
        Ok(Self {
            compressor: ShardingCompressor::new(workers, 1).location(loc!())?,
            shadow: ShadowBuffer::new(),
            shadow_meta: None,
            last_copy_rects: LastCopyRects::EMPTY,
            tile_cache: None,
            cache_seq: 0,
        })
    }

    /// Creates an encoder with `workers` compression threads and an S3-FIFO L2
    /// tile cache configured by `cache_config`.
    pub fn with_tile_cache(workers: NonZeroUsize, cache_config: TileCacheConfig) -> Result<Self> {
        cache_config.validate().location(loc!())?;
        let tile_cache = if cache_config.is_enabled() {
            let mut cache = ServerTileCache::with_config(cache_config);
            cache.mark_reset_pending();
            Some(cache)
        } else {
            None
        };
        Ok(Self {
            compressor: ShardingCompressor::new(workers, 1).location(loc!())?,
            shadow: ShadowBuffer::new(),
            shadow_meta: None,
            last_copy_rects: LastCopyRects::EMPTY,
            tile_cache,
            cache_seq: 0,
        })
    }

    /// Drops the shadow buffer and arms a tile-cache reset on the next frame so
    /// the next encode emits a self-contained keyframe.
    pub fn reset_state(&mut self) {
        self.shadow.clear();
        self.shadow_meta = None;
        self.last_copy_rects = LastCopyRects::EMPTY;
        if let Some(cache) = self.tile_cache.as_mut() {
            cache.reset_for_peer();
        }
    }

    /// Returns a mutable reference to the underlying [`ShardingCompressor`].
    pub fn compressor_mut(&mut self) -> &mut ShardingCompressor {
        &mut self.compressor
    }

    fn encode_impl(
        &mut self,
        pixels: &[u8],
        spec: FrameSpec,
        options: &EncodeOptions<'_>,
        force_keyframe: bool,
        writer: &mut impl Write,
    ) -> Result<RawBufferHeader> {
        #[cfg(not(feature = "jpeg"))]
        if matches!(options.mode, CompressionMode::Hybrid { .. }) {
            bail!("CompressionMode::Hybrid requires the `jpeg` feature");
        }

        let metadata = spec.metadata().location(loc!())?;
        let byte_len = spec.byte_len().location(loc!())?;
        if pixels.len() < byte_len {
            bail!(
                "input pixel buffer too short: got {} bytes, need at least {byte_len} bytes for {}x{} (stride {})",
                pixels.len(),
                spec.width,
                spec.height,
                spec.stride,
            );
        }

        let ptr = pixels.as_ptr();
        // SAFETY: `pixels` is immutable and lives for the entire duration of
        // this call, and `byte_len <= pixels.len()` was verified above.
        let data = unsafe { BufferPointer::new(&ptr, byte_len) };

        let use_incremental =
            !force_keyframe && self.shadow_meta == Some(metadata) && self.shadow.len() >= byte_len;

        let (mut header, prepared) = if use_incremental {
            let bands = options
                .damage
                .and_then(|d| compute_partial_row_bands(d, metadata.width, metadata.height));
            let hints = options.hints.cloned().unwrap_or_default();
            match snapshot_incremental_frame(
                data,
                metadata,
                options.mode,
                bands.as_deref(),
                &mut self.shadow,
                Some(&mut self.last_copy_rects),
                hints,
                self.tile_cache.as_ref(),
                &mut self.compressor,
            ) {
                IncrementalSnapshotOutcome::Unchanged => {
                    let empty_header = RawBufferHeader {
                        frame_seq: options.frame_seq,
                        client: options.client,
                        surface: options.surface,
                        metadata,
                        incremental: true,
                        copy_rects: Vec::new(),
                        reset_tile_cache: None,
                        cache_seq: 0,
                        tile_rects: Vec::new(),
                    };
                    let (tx, rx) = crossbeam_channel::bounded(0);
                    drop(tx);
                    let stream = StreamingCompressedTiles {
                        header: empty_header.clone(),
                        tiles: rx,
                    };
                    stream.framed_write(writer).location(loc!())?;
                    return Ok(empty_header);
                },
                IncrementalSnapshotOutcome::Changed(snapshot) => finalize_incremental_frame(
                    snapshot,
                    options.client,
                    options.surface,
                    &mut self.shadow,
                    self.tile_cache.as_mut(),
                ),
            }
        } else {
            let snapshot = snapshot_full_frame(
                data,
                metadata,
                options.mode,
                &mut self.shadow,
                self.tile_cache.as_ref(),
                &mut self.compressor,
            );
            self.shadow_meta = Some(metadata);
            self.last_copy_rects = LastCopyRects::EMPTY;
            finalize_full_frame(
                snapshot,
                options.client,
                options.surface,
                self.tile_cache.as_mut(),
            )
        };

        header.frame_seq = options.frame_seq;
        if prepared.has_tile_cache_plan() {
            self.cache_seq += 1;
            header.cache_seq = self.cache_seq;
        }
        let returned_header = header.clone();
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        let stream = StreamingCompressedTiles {
            header,
            tiles: tiles_rx,
        };

        let shadow = &mut self.shadow;
        let tile_cache = self.tile_cache.as_mut();
        let compressor = &mut self.compressor;

        let write_res = thread::scope(|scope| {
            let encode_handle = scope.spawn(move || {
                encode_prepared_frame(prepared, shadow, tile_cache, compressor, tiles_tx);
            });
            let res = stream.framed_write(writer).location(loc!());
            encode_handle
                .join()
                .expect("speshka encode thread panicked");
            res
        });
        write_res?;
        Ok(returned_header)
    }

    /// Encodes a frame directly into `writer`, emitting an incremental update
    /// when a matching previous frame is in the shadow buffer or a full frame
    /// otherwise.
    pub fn encode_frame_into(
        &mut self,
        pixels: &[u8],
        spec: FrameSpec,
        options: &EncodeOptions<'_>,
        writer: &mut impl Write,
    ) -> Result<RawBufferHeader> {
        self.encode_impl(pixels, spec, options, false, writer)
    }

    /// Encodes a frame into a newly allocated wire byte vector.
    pub fn encode_frame(
        &mut self,
        pixels: &[u8],
        spec: FrameSpec,
        options: &EncodeOptions<'_>,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_frame_into(pixels, spec, options, &mut out)
            .location(loc!())?;
        Ok(out)
    }

    /// Forces a self-contained full-frame keyframe into `writer` and refreshes
    /// the shadow buffer to match.
    pub fn encode_keyframe_into(
        &mut self,
        pixels: &[u8],
        spec: FrameSpec,
        options: &EncodeOptions<'_>,
        writer: &mut impl Write,
    ) -> Result<RawBufferHeader> {
        self.encode_impl(pixels, spec, options, true, writer)
    }

    /// Forces a self-contained full-frame keyframe into a newly allocated byte
    /// vector and refreshes the shadow buffer to match.
    pub fn encode_keyframe(
        &mut self,
        pixels: &[u8],
        spec: FrameSpec,
        options: &EncodeOptions<'_>,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_keyframe_into(pixels, spec, options, &mut out)
            .location(loc!())?;
        Ok(out)
    }
}

/// Stateful standalone `speshka` decoder supporting both batch (`&[u8] -> &mut [u8]`)
/// and streaming (`impl Read -> &mut [u8]`) frame decoding with parallel scroll
/// copy-rect replay and optional L1/L2 tile caching.
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub struct Decoder {
    decompressor: ShardingDecompressor,
    tile_cache: Option<ClientTileCache>,
}

#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
impl Decoder {
    /// Creates a decoder with `workers` decompression threads and tile caching disabled.
    pub fn new(workers: NonZeroUsize) -> Result<Self> {
        Ok(Self {
            decompressor: ShardingDecompressor::new(workers).location(loc!())?,
            tile_cache: None,
        })
    }

    /// Creates a decoder backed by pure-Rust Zstd (`ruzstd`) and JPEG
    /// (`zune-jpeg`) decoders with tile caching disabled.
    #[cfg(feature = "pure-rust-decode")]
    pub fn new_pure_rust(workers: NonZeroUsize) -> Result<Self> {
        Ok(Self {
            decompressor: ShardingDecompressor::new_pure_rust(workers).location(loc!())?,
            tile_cache: None,
        })
    }

    /// Creates a decoder with `workers` decompression threads and an L1/L2
    /// [`ClientTileCache`].
    pub fn with_tile_cache(
        workers: NonZeroUsize,
        l1_budget_bytes: usize,
        l2_config: TileCacheConfig,
    ) -> Result<Self> {
        l2_config.validate().location(loc!())?;
        let tile_cache = if l2_config.is_enabled() {
            Some(ClientTileCache::with_budgets(l1_budget_bytes, l2_config))
        } else {
            None
        };
        Ok(Self {
            decompressor: ShardingDecompressor::new(workers).location(loc!())?,
            tile_cache,
        })
    }

    /// Creates a pure-Rust decoder (`ruzstd` + `zune-jpeg`) with an L1/L2
    /// [`ClientTileCache`].
    #[cfg(feature = "pure-rust-decode")]
    pub fn with_pure_rust_tile_cache(
        workers: NonZeroUsize,
        l1_budget_bytes: usize,
        l2_config: TileCacheConfig,
    ) -> Result<Self> {
        l2_config.validate().location(loc!())?;
        let tile_cache = if l2_config.is_enabled() {
            Some(ClientTileCache::with_budgets(l1_budget_bytes, l2_config))
        } else {
            None
        };
        Ok(Self {
            decompressor: ShardingDecompressor::new_pure_rust(workers).location(loc!())?,
            tile_cache,
        })
    }

    /// Returns a mutable reference to the underlying [`ShardingDecompressor`].
    pub fn decompressor_mut(&mut self) -> &mut ShardingDecompressor {
        &mut self.decompressor
    }

    /// Decodes one framed `speshka` stream from `reader` directly into `dst`
    /// with row stride `dst_stride` (bytes).
    ///
    /// For incremental frames, `dst` must contain the previous decoded frame's
    /// pixels so unchanged regions and [`crate::CopyRect`] blits preserve state.
    pub fn decode_frame_from(
        &mut self,
        reader: &mut impl Read,
        dst: &mut [u8],
        dst_stride: usize,
    ) -> Result<DecodeResult> {
        let mut decode_outcome: Option<Result<DecodeResult>> = None;
        let decompressor = &mut self.decompressor;
        let tile_cache = &mut self.tile_cache;

        #[cfg(target_arch = "wasm32")]
        {
            let read_res = CompressedTileStream::read_from_stream(reader, |stream| {
                let validated = ValidatedTileStream::new(stream).location(loc!())?;
                let header = validated.header().clone();
                let width = header.metadata.width as usize;
                let height = header.metadata.height as usize;
                let min_stride = width
                    .checked_mul(4)
                    .context(loc!(), "output row width overflow")?;
                if !dst_stride.is_multiple_of(4) || dst_stride < min_stride {
                    bail!(
                        "invalid dst_stride {dst_stride}: expected 4-byte multiple >= {min_stride}"
                    );
                }
                let needed = height
                    .checked_mul(dst_stride)
                    .context(loc!(), "output buffer size overflow")?;
                if dst.len() < needed {
                    bail!(
                        "output buffer too short: got {} bytes, need at least {needed} bytes for {width}x{height} (stride {dst_stride})",
                        dst.len(),
                    );
                }
                let tiles_decoded = header.tile_rects.len();
                let copy_rects_applied = header.copy_rects.len();
                if !header.copy_rects.is_empty() {
                    apply_copy_rects_in_place_parallel(
                        dst,
                        dst_stride,
                        &header.copy_rects,
                        decompressor,
                    );
                }
                decompress_and_unfilter_streaming_with_stride(
                    validated,
                    decompressor,
                    dst,
                    dst_stride,
                    tile_cache.as_mut(),
                )
                .location(loc!())?;
                decode_outcome = Some(Ok(DecodeResult {
                    header,
                    tiles_decoded,
                    copy_rects_applied,
                }));
                Ok(())
            });
            match (read_res, decode_outcome) {
                (Ok(()), Some(res)) => res,
                (Err(err), _) => Err(err),
                (Ok(()), None) => {
                    unreachable!("read_from_stream returned Ok without invoking callback")
                },
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            thread::scope(|scope| {
                let mut join_handle: Option<thread::ScopedJoinHandle<'_, Result<DecodeResult>>> =
                    None;
                let read_res = CompressedTileStream::read_from_stream(reader, |stream| {
                    let validated = ValidatedTileStream::new(stream).location(loc!())?;
                    let header = validated.header().clone();
                    let width = header.metadata.width as usize;
                    let height = header.metadata.height as usize;
                    let min_stride = width
                        .checked_mul(4)
                        .context(loc!(), "output row width overflow")?;
                    if !dst_stride.is_multiple_of(4) || dst_stride < min_stride {
                        bail!(
                            "invalid dst_stride {dst_stride}: expected 4-byte multiple >= {min_stride}"
                        );
                    }
                    let needed = height
                        .checked_mul(dst_stride)
                        .context(loc!(), "output buffer size overflow")?;
                    if dst.len() < needed {
                        bail!(
                            "output buffer too short: got {} bytes, need at least {needed} bytes for {width}x{height} (stride {dst_stride})",
                            dst.len(),
                        );
                    }
                    let tiles_decoded = header.tile_rects.len();
                    let copy_rects_applied = header.copy_rects.len();

                    join_handle = Some(scope.spawn(move || {
                        if !header.copy_rects.is_empty() {
                            apply_copy_rects_in_place_parallel(
                                dst,
                                dst_stride,
                                &header.copy_rects,
                                decompressor,
                            );
                        }
                        decompress_and_unfilter_streaming_with_stride(
                            validated,
                            decompressor,
                            dst,
                            dst_stride,
                            tile_cache.as_mut(),
                        )
                        .location(loc!())?;
                        Ok(DecodeResult {
                            header,
                            tiles_decoded,
                            copy_rects_applied,
                        })
                    }));
                    Ok(())
                });

                if let Some(handle) = join_handle {
                    let worker_res = handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("speshka decode worker thread panicked")));
                    decode_outcome = Some(match (read_res, worker_res) {
                        (Ok(()), Ok(res)) => Ok(res),
                        (Err(read_err), _) => Err(read_err),
                        (Ok(()), Err(worker_err)) => Err(worker_err),
                    });
                } else {
                    decode_outcome = Some(Err(read_res
                        .expect_err("read_from_stream returned Ok without invoking callback")));
                }
            });

            decode_outcome.expect("decode_outcome must be set")
        }
    }

    /// Decodes one framed `speshka` byte buffer directly into `dst` with row
    /// stride `dst_stride` (bytes).
    pub fn decode_frame(
        &mut self,
        encoded: &[u8],
        dst: &mut [u8],
        dst_stride: usize,
    ) -> Result<DecodeResult> {
        let mut cursor = encoded;
        self.decode_frame_from(&mut cursor, dst, dst_stride)
    }
}

#[cfg(test)]
#[path = "codec_tests.rs"]
mod tests;

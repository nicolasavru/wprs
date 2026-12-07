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

use std::assert_matches;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicU32;

use super::assert_canvas_matches_frame;
use super::fill_smooth_photo;
use super::fill_ui_text;
use super::make_textured_document;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ClientTileCache;
use crate::filtering::RowDiffKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rects_in_place;
use crate::filtering::apply_copy_rects_in_place_parallel;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::tile_cache;
use crate::filtering::tile_cache::TileCacheAction;
use crate::filtering::tile_cache::TileQuality;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CacheHitRef;
use crate::serialization::framing::CacheHitRegion;
use crate::serialization::framing::CachePut;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L2_BYTES;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::MAX_TILE_CACHE_SLOTS;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_cache_aba_hit_rate_xrgb_argb_stride_edge_and_4k_two_screens() {
    with_test_codec(|compressor, decompressor| {
        let run_roundtrip = |streaming: StreamingCompressedTiles,
                             decomp: &mut ShardingDecompressor,
                             canvas: &mut [u8],
                             client_cache: &mut ClientTileCache|
         -> (usize, usize, usize) {
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let mut rdr = wire.as_slice();
            let mut rx_stream = None;
            CompressedTileStream::read_from_stream(&mut rdr, |s| {
                rx_stream = Some(s);
                Ok(())
            })
            .unwrap();
            assert!(rdr.is_empty());
            let stream = rx_stream.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let n_hits = tiles
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
                .count();
            let n_tiles = tiles.len();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in tiles {
                tx.send(Ok(t)).unwrap();
            }
            drop(tx);
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(client_cache))
                .unwrap();
            (wire.len(), n_hits, n_tiles)
        };

        // 1. A -> B -> A with Xrgb8888 (varying X padding) and Argb8888,
        //    padded stride, and right/bottom `< 128px` edge tiles.
        let width = 540usize;
        let height = 410usize;
        for (format, pad) in [
            (BufferFormat::Xrgb8888, 16usize),
            (BufferFormat::Argb8888, 8usize),
        ] {
            let stride = width * 4 + pad;
            let len = height * stride;
            let meta = BufferMetadata {
                width: width as i32,
                height: height as i32,
                stride: stride as i32,
                format,
            };
            let doc_a = make_textured_document(width, height, stride, format);
            let mut doc_b = vec![0xBBu8; len];
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    let tile_salt = (x >> 8) * 37 + (y >> 8) * 53;
                    doc_b[off] = ((x * 7 + y * 11 + tile_salt + 33) & 0xFF) as u8;
                    doc_b[off + 1] = ((x * 13 + y * 5 + tile_salt * 3 + 77) & 0xFF) as u8;
                    doc_b[off + 2] = ((x * 3 + y * 19 + tile_salt * 5 + 123) & 0xFF) as u8;
                    doc_b[off + 3] = ((x + y * 3 + tile_salt) & 0xFF) as u8;
                }
            }

            let mut server_cache = ServerTileCache::new();
            let mut client_cache = ClientTileCache::new();
            let mut shadow = ShadowBuffer::new();
            let mut canvas = vec![0xCCu8; len];

            // Frame A (initial full sync populates cache).
            let (wire_a1, hits_a1, tiles_a1) = {
                let ptr = doc_a.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                let mut streaming = None;
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta,
                    CompressionMode::Lossless,
                    Some(&mut shadow),
                    Some(&mut server_cache),
                    compressor,
                    |s| streaming = Some(s),
                );
                run_roundtrip(
                    streaming.unwrap(),
                    decompressor,
                    &mut canvas,
                    &mut client_cache,
                )
            };
            assert_eq!(hits_a1, 0);
            assert!(tiles_a1 > 0);
            assert_canvas_matches_frame(&canvas, &doc_a, meta, 0xCC);

            // Frame B (tab switch to B).
            let (_, hits_b, _) = {
                let ptr = doc_b.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                let mut streaming = None;
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    Some(&mut server_cache),
                    compressor,
                    |s| streaming = Some(s),
                );
                run_roundtrip(
                    streaming.unwrap(),
                    decompressor,
                    &mut canvas,
                    &mut client_cache,
                )
            };
            assert_eq!(hits_b, 0);
            assert_canvas_matches_frame(&canvas, &doc_b, meta, 0xCC);

            // Frame A again (perturb X byte on Xrgb8888 to prove X padding is ignored).
            let mut doc_a_ret = doc_a.clone();
            if format == BufferFormat::Xrgb8888 {
                for y in 0..height {
                    for x in 0..width {
                        doc_a_ret[y * stride + x * 4 + 3] ^= 0xA5;
                    }
                }
            }
            let (wire_a2, hits_a2, tiles_a2) = {
                let ptr = doc_a_ret.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                let mut streaming = None;
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    Some(&mut server_cache),
                    compressor,
                    |s| streaming = Some(s),
                );
                run_roundtrip(
                    streaming.unwrap(),
                    decompressor,
                    &mut canvas,
                    &mut client_cache,
                )
            };
            assert_eq!(
                hits_a2, tiles_a2,
                "expected 100% cache hit on return-to-A ({format:?})"
            );
            assert!(
                wire_a2 * 10 < wire_a1,
                "expected >10x wire reduction on A->B->A: {wire_a2} B vs {wire_a1} B"
            );
            assert_canvas_matches_frame(&canvas, &doc_a_ret, meta, 0xCC);

            // On Argb8888, flipping alpha in one pixel after switching back via B
            // must miss that quadrant while all other tiles still hit.
            if format == BufferFormat::Argb8888 {
                let ptr_b = doc_b.as_ptr();
                let bp_b = unsafe { BufferPointer::new(&ptr_b, len) };
                let mut s_b = None;
                filter_and_compress_incremental_streaming(
                    bp_b,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    Some(&mut server_cache),
                    compressor,
                    |s| s_b = Some(s),
                );
                run_roundtrip(s_b.unwrap(), decompressor, &mut canvas, &mut client_cache);

                let mut doc_a_alpha = doc_a;
                doc_a_alpha[5 * stride + 5 * 4 + 3] ^= 0x40;
                let ptr_aa = doc_a_alpha.as_ptr();
                let bp_aa = unsafe { BufferPointer::new(&ptr_aa, len) };
                let mut s_aa = None;
                filter_and_compress_incremental_streaming(
                    bp_aa,
                    ClientId(1),
                    WlSurfaceId(10),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    Some(&mut server_cache),
                    compressor,
                    |s| s_aa = Some(s),
                );
                let (_, hits_aa, tiles_aa) =
                    run_roundtrip(s_aa.unwrap(), decompressor, &mut canvas, &mut client_cache);
                assert_eq!(hits_aa + 1, tiles_aa);
                assert_canvas_matches_frame(&canvas, &doc_a_alpha, meta, 0xCC);
            }
        }

        // 2. Two full 4K screens (`3840x2160` A -> B -> A) fit cleanly inside
        //    `MAX_TILE_CACHE_SLOTS = 1024` and `MAX_TILE_CACHE_BYTES = 64 MiB`
        //    with 100% cache hit rate on return-to-A!
        let w4k = 3840usize;
        let h4k = 2160usize;
        let stride4k = w4k * 4;
        let len4k = h4k * stride4k;
        let meta4k = BufferMetadata {
            width: w4k as i32,
            height: h4k as i32,
            stride: stride4k as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mut tab_a = vec![0u8; len4k];
        let mut tab_b = vec![0u8; len4k];
        for ty in 0..h4k.div_ceil(128) {
            for tx in 0..w4k.div_ceil(128) {
                let id = (ty * 32 + tx) as u32;
                let px_a = [(id & 0xFF) as u8, ((id >> 8) & 0xFF) as u8, 0x10, 0xFF];
                let px_b = [(id & 0xFF) as u8, ((id >> 8) & 0xFF) as u8, 0x90, 0xFF];
                let y0 = ty * 128;
                let y1 = (y0 + 128).min(h4k);
                let x0 = tx * 128;
                let x1 = (x0 + 128).min(w4k);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let off = y * stride4k + x * 4;
                        let grad_a = [
                            px_a[0].wrapping_add((x & 0x1F) as u8),
                            px_a[1].wrapping_add((y & 0x1F) as u8),
                            px_a[2],
                            0xFF,
                        ];
                        let grad_b = [
                            px_b[0].wrapping_add((x & 0x1F) as u8),
                            px_b[1].wrapping_add((y & 0x1F) as u8),
                            px_b[2],
                            0xFF,
                        ];
                        tab_a[off..off + 4].copy_from_slice(&grad_a);
                        tab_b[off..off + 4].copy_from_slice(&grad_b);
                    }
                }
            }
        }
        let mut srv4k = ServerTileCache::new();
        let mut cli4k = ClientTileCache::new();
        let mut shadow4k = ShadowBuffer::new();
        let mut canvas4k = vec![0u8; len4k];
        {
            let p = tab_a.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len4k) };
            let mut s = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(40),
                meta4k,
                CompressionMode::Lossless,
                Some(&mut shadow4k),
                Some(&mut srv4k),
                compressor,
                |st| s = Some(st),
            );
            let (_, hits, tiles) =
                run_roundtrip(s.unwrap(), decompressor, &mut canvas4k, &mut cli4k);
            assert_eq!(hits, 0);
            assert_eq!(tiles, 15 * 9);
        }
        {
            let p = tab_b.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len4k) };
            let mut s = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(40),
                meta4k,
                CompressionMode::Lossless,
                None,
                &mut shadow4k,
                Some(&mut srv4k),
                compressor,
                |st| s = Some(st),
            );
            let (_, hits, tiles) =
                run_roundtrip(s.unwrap(), decompressor, &mut canvas4k, &mut cli4k);
            assert_eq!(hits, 0);
            assert_eq!(tiles, 15 * 9);
        }
        assert!(srv4k.occupied_slots() <= MAX_TILE_CACHE_SLOTS);
        assert!(cli4k.used_bytes() <= DEFAULT_TILE_CACHE_L2_BYTES);
        assert_eq!(srv4k.used_bytes(), cli4k.used_bytes());
        assert_eq!(
            cli4k.l1_occupied_slots(),
            0,
            "cold CachePut frames must not allocate raw L1 slots"
        );
        assert_eq!(cli4k.l1_used_bytes(), 0);
        {
            let p = tab_a.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len4k) };
            let mut s = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(40),
                meta4k,
                CompressionMode::Lossless,
                None,
                &mut shadow4k,
                Some(&mut srv4k),
                compressor,
                |st| s = Some(st),
            );
            let (_, hits, tiles) =
                run_roundtrip(s.unwrap(), decompressor, &mut canvas4k, &mut cli4k);
            assert_eq!(hits, 15 * 9, "4K A->B->A must hit 100% of all 135 tiles");
            assert_eq!(tiles, 15 * 9);
            assert_eq!(
                cli4k.l1_occupied_slots(),
                15 * 9,
                "first L2 return must promote hit tiles into local raw L1"
            );
            assert_eq!(canvas4k, tab_a);
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_cache_quadrant_subregion_hits_and_uncoalescing() {
    use crate::serialization::framing::CacheHitRegion;

    with_test_codec(|compressor, decompressor| {
        let width = 384usize;
        let height = 512usize;
        let stride = width * 4;
        let len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let base = make_textured_document(width, height, stride, BufferFormat::Xrgb8888);

        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        let apply = |streaming: StreamingCompressedTiles,
                     decomp: &mut ShardingDecompressor,
                     canvas: &mut [u8],
                     cli: &mut ClientTileCache|
         -> Vec<CompressedTile> {
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            tiles
        };

        // Frame 0: full frame caches four `256x256`/`128x256` parent slots.
        {
            let p = base.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            let tiles = apply(s.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(tiles.len(), 4);
            assert_canvas_matches_frame(&canvas, &base, meta, 0);
        }

        // Frame 1: open popup covering 1 quadrant from each of the 4 parent tiles
        // (including BottomLeft of the vertical-only 128x256 tile at `(256, 128)`!).
        let mut popup = base.clone();
        for y in 140..360 {
            for x in 140..360 {
                let off = y * stride + x * 4;
                popup[off..off + 4].copy_from_slice(&[((x + y) & 0xFF) as u8, 0x40, 0xC0, 0xFF]);
            }
        }
        {
            let p = popup.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            let tiles = apply(s.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(tiles.len(), 4);
            assert!(tiles.iter().all(|t| t.cache_put.is_some()));
            assert_canvas_matches_frame(&canvas, &popup, meta, 0);
        }

        // Frame 2: close popup -> all 4 restored `128x128` quadrants MUST hit
        // sub-regions of Frame 0's cached parent slots immediately on first return!
        {
            let p = base.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            let tiles = apply(s.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(tiles.len(), 4);
            let mut regions = Vec::new();
            for t in &tiles {
                match &t.payload {
                    TilePayload::CacheHit(href) => regions.push(href.region),
                    other => panic!("expected quadrant CacheHit on popup close: {other:?}"),
                }
            }
            assert!(regions.contains(&CacheHitRegion::BottomRight));
            assert!(regions.contains(&CacheHitRegion::BottomLeft));
            assert!(regions.contains(&CacheHitRegion::TopRight));
            assert!(regions.contains(&CacheHitRegion::TopLeft));
            assert_canvas_matches_frame(&canvas, &base, meta, 0);
        }

        // Frame 3: partial-hit un-coalescing! Mutate all 4 quadrants of `(0,0,256,256)`
        // where BR matches the cached popup quadrant and TL/TR/BL are brand new ->
        // `plan_frame` must un-coalesce into 1 `CacheHit` + 3 `CachePut` quadrants.
        let mut mixed = base;
        for y in 0..128 {
            for x in 0..256 {
                let off = y * stride + x * 4;
                mixed[off] ^= 0x55;
            }
        }
        for y in 128..256 {
            for x in 0..128 {
                let off = y * stride + x * 4;
                mixed[off + 1] ^= 0x77;
            }
        }
        for y in 128..256 {
            for x in 128..256 {
                let off = y * stride + x * 4;
                mixed[off..off + 4].copy_from_slice(&popup[off..off + 4]);
            }
        }
        {
            let p = mixed.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            assert_eq!(diff.dirty_tiles.len(), 4);
            let tiles = apply(s.unwrap(), decompressor, &mut canvas, &mut cli);
            let hits = tiles
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
                .count();
            let puts = tiles.iter().filter(|t| t.cache_put.is_some()).count();
            assert_eq!((hits, puts), (1, 3));
            assert_canvas_matches_frame(&canvas, &mixed, meta, 0);
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_cache_intraframe_dedup_pinning_eviction_and_byte_cap() {
    with_test_codec(|compressor, decompressor| {
        let apply_full = |frame: &[u8],
                          meta: BufferMetadata,
                          srv: &mut ServerTileCache,
                          cli: &mut ClientTileCache,
                          comp: &mut ShardingCompressor,
                          decomp: &mut ShardingDecompressor|
         -> (RawBufferHeader, Vec<CompressedTile>, Vec<u8>) {
            let p = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, frame.len()) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(5),
                meta,
                CompressionMode::Lossless,
                None,
                Some(srv),
                comp,
                |s| streaming = Some(s),
            );
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: header.clone(),
                tiles: rx,
            })
            .unwrap();
            let mut out = vec![0xAAu8; frame.len()];
            decompress_and_unfilter_streaming(validated, decomp, &mut out, Some(cli)).unwrap();
            (header, tiles, out)
        };

        // 1. Intra-frame dedup: `1024x256` frame with 4 identical `256x256` tiles ->
        //    exactly 1 tile is `CachePut(0)`, other 3 are `CacheHit(0)` in the SAME frame!
        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let meta_dup = BufferMetadata {
            width: 1024,
            height: 256,
            stride: 1024 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let tile_pat = make_textured_document(256, 256, 256 * 4, BufferFormat::Xrgb8888);
        let mut dup_frame = vec![0u8; 1024 * 256 * 4];
        for y in 0..256 {
            for rep in 0..4 {
                let dst = y * 1024 * 4 + rep * 256 * 4;
                let src = y * 256 * 4;
                dup_frame[dst..dst + 256 * 4].copy_from_slice(&tile_pat[src..src + 256 * 4]);
            }
        }
        let (_, mut tiles, out) = apply_full(
            &dup_frame,
            meta_dup,
            &mut srv,
            &mut cli,
            compressor,
            decompressor,
        );
        tiles.sort_by_key(|t| t.tile_idx);
        assert_eq!(tiles.len(), 4);
        let put_tiles: Vec<&CompressedTile> =
            tiles.iter().filter(|t| t.cache_put.is_some()).collect();
        assert_eq!(put_tiles.len(), 1, "exactly 1 tile must be CachePut");
        let put_slot = put_tiles[0].cache_put.unwrap().slot_id;
        assert_eq!(put_slot, 0, "first cold-fill slot must be 0");
        let hit_tiles: Vec<&CompressedTile> =
            tiles.iter().filter(|t| t.cache_put.is_none()).collect();
        assert_eq!(hit_tiles.len(), 3);
        for t in hit_tiles {
            assert_matches!(
                t.payload,
                TilePayload::CacheHit(href) if href.slot_id == put_slot
            );
        }
        assert_eq!(srv.occupied_slots(), 1);
        assert_eq!(cli.occupied_slots(), 1);
        assert_eq!(srv.used_bytes(), cli.used_bytes());
        assert_canvas_matches_frame(&out, &dup_frame, meta_dup, 0);

        // Repeat direct concurrent cold-fill encode on an 8-tile mixed frame
        // (5 unique + 3 duplicates) across parallel worker schedules: each
        // equivalence class must yield exactly 1 CachePut + matching
        // CacheHits, unique slots `0..5`, and bit-exact decode.
        let meta_det = BufferMetadata {
            width: 1024,
            height: 512,
            stride: 1024 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut det_frame = make_textured_document(1024, 512, 1024 * 4, BufferFormat::Xrgb8888);
        // Copy tile (0,0) into (512,0) and (256,256), and tile (256,0) into (768,256).
        for y in 0..256 {
            let row0 = y * 1024 * 4;
            let row1 = (y + 256) * 1024 * 4;
            let t0: Vec<u8> = det_frame[row0..row0 + 256 * 4].to_vec();
            let t1: Vec<u8> = det_frame[row0 + 256 * 4..row0 + 512 * 4].to_vec();
            det_frame[row0 + 512 * 4..row0 + 768 * 4].copy_from_slice(&t0);
            det_frame[row1 + 256 * 4..row1 + 512 * 4].copy_from_slice(&t0);
            det_frame[row1 + 768 * 4..row1 + 1024 * 4].copy_from_slice(&t1);
        }
        for _ in 0..4 {
            srv.clear();
            cli.clear();
            let (_, mut det_tiles, det_out) = apply_full(
                &det_frame,
                meta_det,
                &mut srv,
                &mut cli,
                compressor,
                decompressor,
            );
            det_tiles.sort_by_key(|t| t.tile_idx);
            assert_eq!(det_tiles.len(), 8);
            assert_eq!(srv.occupied_slots(), 5);
            assert_eq!(cli.occupied_slots(), 5);
            assert_eq!(srv.used_bytes(), cli.used_bytes());

            let mut used_slots = Vec::new();
            let check_group = |group: &[usize], used: &mut Vec<u32>| {
                let mut group_put = None;
                for &idx in group {
                    if let Some(p) = det_tiles[idx].cache_put {
                        assert!(group_put.is_none(), "duplicate Put in equivalence group");
                        group_put = Some(p.slot_id);
                        used.push(p.slot_id);
                    }
                }
                let slot = group_put.expect("equivalence group must have 1 CachePut");
                for &idx in group {
                    if det_tiles[idx].cache_put.is_none() {
                        assert_matches!(
                            det_tiles[idx].payload,
                            TilePayload::CacheHit(href) if href.slot_id == slot
                        );
                    }
                }
            };
            check_group(&[0, 2, 5], &mut used_slots);
            check_group(&[1, 7], &mut used_slots);
            check_group(&[3], &mut used_slots);
            check_group(&[4], &mut used_slots);
            check_group(&[6], &mut used_slots);
            used_slots.sort_unstable();
            assert_eq!(used_slots, vec![0, 1, 2, 3, 4]);
            assert_canvas_matches_frame(&det_out, &det_frame, meta_det, 0);
        }

        // 2. Eviction + byte-cap + lockstep stress under a tight L2 budget:
        //    Fill all `small_cfg.max_slots = 40` slots with unique `128x128`
        //    tiles, then emit a frame hitting the oldest tile while adding
        //    larger textured `256x256` tiles -> forces deterministic S3-FIFO
        //    eviction with zero `evict_slots` wire overhead and exact
        //    server/client `used_bytes` and `occupied_slots` parity!
        let small_cfg = TileCacheConfig::new(24 * 1024, 40).unwrap();
        let mut srv_ev = ServerTileCache::with_config(small_cfg);
        let mut cli_ev = ClientTileCache::with_budgets(4 * 1024 * 1024, small_cfg);
        let meta_128 = BufferMetadata {
            width: 128,
            height: 128,
            stride: 128 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let make_unique_128 = |id: u32| -> Vec<u8> {
            let px = [
                (id & 0xFF) as u8,
                ((id >> 8) & 0xFF) as u8,
                ((id >> 16) & 0xFF) as u8,
                0xFF,
            ];
            let mut buf = px.repeat(128 * 128);
            // Perturb pixel 0 so the tile is non-solid and eligible for caching.
            buf[0] ^= 0xFF;
            buf[1] ^= 0x55;
            buf[2] ^= 0xAA;
            buf
        };
        for id in 0..40u32 {
            let f = make_unique_128(id);
            let (_, _, out) = apply_full(
                &f,
                meta_128,
                &mut srv_ev,
                &mut cli_ev,
                compressor,
                decompressor,
            );
            assert_eq!(out, f);
        }
        assert_eq!(srv_ev.occupied_slots(), 40);
        assert_eq!(cli_ev.occupied_slots(), 40);
        assert_eq!(srv_ev.used_bytes(), cli_ev.used_bytes());
        assert!(srv_ev.used_bytes() <= small_cfg.l2_budget_bytes as usize);

        let meta_ev = BufferMetadata {
            width: 768,
            height: 256,
            stride: 768 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut ev_frame = make_textured_document(768, 256, 768 * 4, BufferFormat::Xrgb8888);
        // Put oldest id=0 into `(0, 0, 128, 128)` so Pass 1 hits & bumps it!
        let oldest_tile = make_unique_128(0);
        for y in 0..128 {
            let dst = y * 768 * 4;
            let src = y * 128 * 4;
            ev_frame[dst..dst + 128 * 4].copy_from_slice(&oldest_tile[src..src + 128 * 4]);
        }
        let (_, tiles_ev, out_ev) = apply_full(
            &ev_frame,
            meta_ev,
            &mut srv_ev,
            &mut cli_ev,
            compressor,
            decompressor,
        );
        assert!(
            tiles_ev
                .iter()
                .any(|t| matches!(t.payload, TilePayload::CacheHit(_))),
            "oldest slot id=0 must be hit in Pass 1"
        );
        assert!(srv_ev.used_bytes() <= small_cfg.l2_budget_bytes as usize);
        assert_eq!(srv_ev.used_bytes(), cli_ev.used_bytes());
        assert_eq!(srv_ev.occupied_slots(), cli_ev.occupied_slots());
        assert_eq!(srv_ev.small_slots(), cli_ev.small_slots());
        assert_eq!(srv_ev.main_slots(), cli_ev.main_slots());
        assert_canvas_matches_frame(&out_ev, &ev_frame, meta_ev, 0);

        // 3. Single giant frame exceeding `max_frame_puts` gracefully emits
        //    `Uncached` for overflow tiles without panicking or overflowing
        //    the headroom slot pool.
        let mut srv_overflow = ServerTileCache::with_config(small_cfg);
        let max_puts = small_cfg.max_frame_puts();
        let mut entries = Vec::with_capacity(max_puts + 6);
        let mut scans = Vec::with_capacity(max_puts + 6);
        for i in 0..(max_puts + 6) {
            entries.push(BaseScanEntry::Strip1D {
                rect: TileRect {
                    x: 0,
                    y: i as u32,
                    w: 16,
                    h: 1,
                },
                slot_idx: i,
            });
            let mut h = [0u8; 16];
            h[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            scans.push(tile_hash::TileHashResult {
                hash: h,
                meta: RectScanMeta::UNKNOWN,
            });
        }
        let plan =
            srv_overflow.plan_frame(&entries, None, &scans, false, CompressionMode::Lossless);
        assert_eq!(plan.actions.len(), max_puts + 6);
        let n_put = plan
            .actions
            .iter()
            .filter(|a| matches!(a, TileCacheAction::Put(_)))
            .count();
        let n_uncached = plan
            .actions
            .iter()
            .filter(|a| matches!(a, TileCacheAction::Uncached))
            .count();
        assert_eq!(n_put, max_puts);
        assert_eq!(n_uncached, 6);
        assert_eq!(plan.planned_puts.len(), max_puts);
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_cache_hybrid_lossless_lossy_quality_isolation() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let meta = BufferMetadata {
            width: 512,
            height: 512,
            stride: 512 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let len = 512 * 512 * 4;
        let mut frame_a = vec![0u8; len];
        fill_ui_text(&mut frame_a, 512, tr(0, 0, 256, 256), false);
        fill_smooth_photo(&mut frame_a, 512, tr(256, 0, 256, 256), 0xFF);
        fill_ui_text(&mut frame_a, 512, tr(0, 256, 128, 128), false);
        fill_smooth_photo(&mut frame_a, 512, tr(128, 256, 128, 128), 0xFF);
        fill_smooth_photo(&mut frame_a, 512, tr(0, 384, 256, 128), 0xFF);
        fill_smooth_photo(&mut frame_a, 512, tr(256, 256, 256, 256), 0xFF);

        let frame_b = vec![0x33u8; len];

        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        let run_step = |frame: &[u8],
                        full: bool,
                        mode: CompressionMode,
                        shadow: &mut ShadowBuffer,
                        srv: &mut ServerTileCache,
                        cli: &mut ClientTileCache,
                        canvas: &mut [u8],
                        comp: &mut ShardingCompressor,
                        decomp: &mut ShardingDecompressor|
         -> (Vec<TileRect>, Vec<CompressedTile>) {
            let p = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut streaming = None;
            if full {
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(9),
                    meta,
                    mode,
                    Some(shadow),
                    Some(srv),
                    comp,
                    |s| streaming = Some(s),
                );
            } else {
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(9),
                    meta,
                    mode,
                    None,
                    shadow,
                    Some(srv),
                    comp,
                    |s| streaming = Some(s),
                );
            }
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: header.clone(),
                tiles: rx,
            })
            .unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            (header.tile_rects, tiles)
        };

        let hybrid_85 = CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        };
        let hybrid_95 = CompressionMode::Hybrid {
            quality: JpegQuality::new(95).unwrap(),
            subsamp: JpegSubsamp::Sub444,
        };

        run_step(
            &frame_a,
            true,
            hybrid_85,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let hybrid_a_canvas = canvas.clone();
        run_step(
            &frame_b,
            false,
            hybrid_85,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );

        // Same Hybrid mode hits 100% with zero extra generation loss.
        let (_, tiles_same) = run_step(
            &frame_a,
            false,
            hybrid_85,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        assert!(
            tiles_same
                .iter()
                .all(|t| matches!(t.payload, TilePayload::CacheHit(_)))
        );
        assert_eq!(canvas, hybrid_a_canvas);

        // Higher Hybrid(q=95, Sub444): promoted lossless text tiles/quadrants HIT,
        // while q=85 lossy JPEG tiles MISS.
        run_step(
            &frame_b,
            false,
            hybrid_95,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let (rects_95, tiles_95) = run_step(
            &frame_a,
            false,
            hybrid_95,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let hit_rects_95: Vec<TileRect> = tiles_95
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
            .map(|t| rects_95[t.tile_idx as usize])
            .collect();
        assert!(hit_rects_95.contains(&tr(0, 0, 256, 256)));
        assert!(hit_rects_95.contains(&tr(0, 256, 128, 128)));
        assert!(!hit_rects_95.contains(&tr(256, 0, 256, 256)));

        // Lossless mode: promoted lossless text tiles/quadrants HIT; lossy JPEG tiles
        // MISS and re-encode bit-exact.
        run_step(
            &frame_b,
            false,
            CompressionMode::Lossless,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let (rects_ll, tiles_ll) = run_step(
            &frame_a,
            false,
            CompressionMode::Lossless,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let hit_rects_ll: Vec<TileRect> = tiles_ll
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
            .map(|t| rects_ll[t.tile_idx as usize])
            .collect();
        assert!(hit_rects_ll.contains(&tr(0, 0, 256, 256)));
        assert!(hit_rects_ll.contains(&tr(0, 256, 128, 128)));
        assert!(!hit_rects_ll.contains(&tr(256, 0, 256, 256)));
        assert_eq!(canvas, frame_a, "Lossless refresh must be 100% bit-exact");

        // Returning under Hybrid now hits the upgraded Lossless slots cleanly.
        run_step(
            &frame_b,
            false,
            hybrid_85,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let (_, tiles_upgraded) = run_step(
            &frame_a,
            false,
            hybrid_85,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        assert!(
            tiles_upgraded
                .iter()
                .all(|t| matches!(t.payload, TilePayload::CacheHit(_)))
        );
        assert_eq!(canvas, frame_a);
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_cache_with_scroll_rect_and_malformed_decode_rejections() {
    use crate::serialization::framing::CacheHitRegion;

    with_test_codec(|compressor, decompressor| {
        // 1. Scroll down then back up: ScrollRect + CacheHit + CachePut in the same frame!
        let width = 768usize;
        let height = 512usize;
        let stride = width * 4;
        let len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let doc = make_textured_document(width, height + 256, stride, BufferFormat::Xrgb8888);
        let f_top = doc[0..len].to_vec();
        let f_down = doc[128 * stride..128 * stride + len].to_vec();

        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        let apply_scroll = |streaming: StreamingCompressedTiles,
                            decomp: &mut ShardingDecompressor,
                            canvas: &mut [u8],
                            cli: &mut ClientTileCache|
         -> (Vec<CopyRect>, Vec<CompressedTile>) {
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            let crs = validated.copy_rects().to_vec();
            if !crs.is_empty() {
                apply_copy_rects_in_place(canvas, stride, &crs);
            }
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            (crs, tiles)
        };

        {
            let p = f_top.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(3),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            apply_scroll(s.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_canvas_matches_frame(&canvas, &f_top, meta, 0);
        }
        {
            let p = f_down.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(3),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            let (crs, _) = apply_scroll(s.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(crs.len(), 1);
            assert_eq!(crs[0].dy(), -128);
            assert_canvas_matches_frame(&canvas, &f_down, meta, 0);
        }
        let mut f_back = f_top;
        f_back[10 * stride + (width - 10) * 4] ^= 0x55;
        {
            let p = f_back.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut s = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(3),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |st| s = Some(st),
            );
            let (crs, tiles) = apply_scroll(s.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(crs.len(), 1);
            assert_eq!(crs[0].dy(), 128);
            let hits = tiles
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
                .count();
            let puts = tiles.iter().filter(|t| t.cache_put.is_some()).count();
            assert!(
                hits >= 5,
                "expected cached top quadrants to hit: hits={hits}"
            );
            assert_eq!(puts, 1, "modified top-right quadrant must CachePut");
            assert_canvas_matches_frame(&canvas, &f_back, meta, 0);
        }

        // 2. Malformed decode & `ValidatedTileStream::new` rejections.
        let m64 = BufferMetadata {
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let r64 = TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        };
        let make_hdr = |meta: BufferMetadata,
                        reset: Option<TileCacheConfig>,
                        rects: Vec<TileRect>| RawBufferHeader {
            frame_seq: 0,
            client: ClientId(1),
            surface: WlSurfaceId(1),
            metadata: meta,
            incremental: true,
            copy_rects: Vec::new(),
            reset_tile_cache: reset,
            cache_seq: 0,
            tile_rects: rects,
        };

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
                l2_budget_bytes: u32::MAX,
                max_slots: 1024,
            },
            TileCacheConfig {
                l2_budget_bytes: 1024 * 1024,
                max_slots: MAX_TILE_CACHE_SLOTS as u32 + 1,
            },
        ] {
            let (_tx, rx) = crossbeam_channel::unbounded();
            assert!(
                ValidatedTileStream::new(CompressedTileStream {
                    header: make_hdr(m64, Some(bad_cfg), vec![]),
                    tiles: rx,
                })
                .is_err()
            );
        }

        let decode_custom = |header: RawBufferHeader,
                             tiles: Vec<CompressedTile>,
                             cache: Option<&mut ClientTileCache>,
                             decomp: &mut ShardingDecompressor|
         -> Result<()> {
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in tiles {
                tx.send(Ok(t)).unwrap();
            }
            drop(tx);
            let byte_len = header.metadata.height as usize * header.metadata.stride as usize;
            let mut out = vec![0u8; byte_len];
            let validated = ValidatedTileStream::new(CompressedTileStream { header, tiles: rx })?;
            decompress_and_unfilter_streaming(validated, decomp, &mut out, cache)
        };

        let mut mal_cache = ClientTileCache::new();

        // CacheHit referencing empty slot -> Err.
        assert!(
            decode_custom(
                make_hdr(m64, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::CacheHit(CacheHitRef {
                        slot_id: 7,
                        region: CacheHitRegion::Full,
                    }),
                }],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // Populate slot 7 as 64x64 Xrgb8888.
        decode_custom(
            make_hdr(m64, None, vec![r64]),
            vec![CompressedTile {
                tile_idx: 0,
                cache_put: Some(CachePut::small(7)),
                payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
            }],
            Some(&mut mal_cache),
            decompressor,
        )
        .unwrap();

        // Dimension mismatch (32x32 rect hitting 64x64 Full slot) -> Err.
        assert!(
            decode_custom(
                make_hdr(
                    m64,
                    None,
                    vec![TileRect {
                        x: 0,
                        y: 0,
                        w: 32,
                        h: 32,
                    }]
                ),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::CacheHit(CacheHitRef {
                        slot_id: 7,
                        region: CacheHitRegion::Full,
                    }),
                }],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // `has_alpha` mismatch (Argb8888 frame hitting Xrgb8888 slot 7) -> Err.
        let m64_argb = BufferMetadata {
            format: BufferFormat::Argb8888,
            ..m64
        };
        assert!(
            decode_custom(
                make_hdr(m64_argb, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::CacheHit(CacheHitRef {
                        slot_id: 7,
                        region: CacheHitRegion::Full,
                    }),
                }],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // Duplicate `cache_put` slot_id in the same frame -> Err.
        assert!(
            decode_custom(
                make_hdr(
                    m64,
                    None,
                    vec![
                        TileRect {
                            x: 0,
                            y: 0,
                            w: 32,
                            h: 64,
                        },
                        TileRect {
                            x: 32,
                            y: 0,
                            w: 32,
                            h: 64,
                        },
                    ]
                ),
                vec![
                    CompressedTile {
                        tile_idx: 0,
                        cache_put: Some(CachePut::small(9)),
                        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
                    },
                    CompressedTile {
                        tile_idx: 1,
                        cache_put: Some(CachePut::small(9)),
                        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
                    },
                ],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // `CachePut` overwriting an already-occupied slot (7) -> Err.
        assert!(
            decode_custom(
                make_hdr(m64, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: Some(CachePut::small(7)),
                    payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
                }],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // `CacheHit` with `cache_put: Some(_)` -> Err.
        assert!(
            decode_custom(
                make_hdr(m64, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: Some(CachePut::small(8)),
                    payload: TilePayload::CacheHit(CacheHitRef {
                        slot_id: 7,
                        region: CacheHitRegion::Full,
                    }),
                }],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // Out-of-range `slot_id` (>= active `slot_id_limit`) -> Err.
        let bad_slot = mal_cache.active_l2().slot_id_limit() as u32;
        assert!(
            decode_custom(
                make_hdr(m64, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: Some(CachePut::small(bad_slot)),
                    payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
                }],
                Some(&mut mal_cache),
                decompressor,
            )
            .is_err()
        );

        // In-band reset exceeding client's configured L2 budget -> Err.
        let mut small_cli =
            ClientTileCache::with_budgets(0, TileCacheConfig::new(1024 * 1024, 256).unwrap());
        assert!(
            decode_custom(
                make_hdr(m64, Some(TileCacheConfig::DEFAULT), vec![]),
                vec![],
                Some(&mut small_cli),
                decompressor,
            )
            .is_err()
        );

        // Cache ops when `tile_cache` is `None` -> Err.
        assert!(
            decode_custom(
                make_hdr(m64, Some(TileCacheConfig::DEFAULT), vec![]),
                vec![],
                None,
                decompressor,
            )
            .is_err()
        );
        assert!(
            decode_custom(
                make_hdr(m64, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: Some(CachePut::small(0)),
                    payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
                }],
                None,
                decompressor,
            )
            .is_err()
        );
        assert!(
            decode_custom(
                make_hdr(m64, None, vec![r64]),
                vec![CompressedTile {
                    tile_idx: 0,
                    cache_put: None,
                    payload: TilePayload::CacheHit(CacheHitRef {
                        slot_id: 0,
                        region: CacheHitRegion::Full,
                    }),
                }],
                None,
                decompressor,
            )
            .is_err()
        );
    });
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_in_register_solid_cache_non_pollution_and_argb_opaque_roundtrip() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };

        let run_full = |frame: &[u8],
                        meta: BufferMetadata,
                        mode: CompressionMode,
                        shadow: Option<&mut ShadowBuffer>,
                        srv: Option<&mut ServerTileCache>,
                        cli: Option<&mut ClientTileCache>,
                        comp: &mut ShardingCompressor,
                        decomp: &mut ShardingDecompressor|
         -> (Vec<CompressedTile>, Vec<u8>) {
            let p = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, frame.len()) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(7),
                meta,
                mode,
                shadow,
                srv,
                comp,
                |s| st = Some(s),
            );
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            let mut out = vec![0xA5u8; frame.len()];
            decompress_and_unfilter_streaming(validated, decomp, &mut out, cli).unwrap();
            (tiles, out)
        };

        let run_inc = |frame: &[u8],
                       meta: BufferMetadata,
                       mode: CompressionMode,
                       shadow: &mut ShadowBuffer,
                       srv: Option<&mut ServerTileCache>,
                       cli: Option<&mut ClientTileCache>,
                       canvas: &mut [u8],
                       comp: &mut ShardingCompressor,
                       decomp: &mut ShardingDecompressor|
         -> Vec<CompressedTile> {
            let p = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, frame.len()) };
            let mut st = None;
            let res = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(7),
                meta,
                mode,
                None,
                shadow,
                srv,
                comp,
                |s| st = Some(s),
            );
            if res.is_unchanged() {
                return Vec::new();
            }
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            if !validated.copy_rects().is_empty() {
                apply_copy_rects_in_place(canvas, meta.stride as usize, validated.copy_rects());
            }
            decompress_and_unfilter_streaming(validated, decomp, canvas, cli).unwrap();
            tiles
        };

        // 1. All-solid frames (Xrgb with garbage X bytes, Argb opaque, Argb translucent):
        //    MUST allocate 0 ServerTileCache and 0 ClientTileCache slots!
        let width = 512usize;
        let height = 512usize;
        let stride = width * 4;
        let len = height * stride;
        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();

        for (fmt, px, garbage_x) in [
            (BufferFormat::Xrgb8888, [0x11, 0x22, 0x33, 0xFF], true),
            (BufferFormat::Argb8888, [0x44, 0x55, 0x66, 0xFF], false),
            (BufferFormat::Argb8888, [0x77, 0x88, 0x99, 0x80], false),
        ] {
            let meta = BufferMetadata {
                width: width as i32,
                height: height as i32,
                stride: stride as i32,
                format: fmt,
            };
            let mut frame = vec![0u8; len];
            for (i, dst) in frame.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *dst = [
                    px[0],
                    px[1],
                    px[2],
                    if garbage_x { (i * 19) as u8 } else { px[3] },
                ];
            }
            let (tiles, out) = run_full(
                &frame,
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                Some(&mut cli),
                compressor,
                decompressor,
            );
            assert_eq!(srv.occupied_slots(), 0, "solid frame polluted server cache");
            assert_eq!(cli.occupied_slots(), 0, "solid frame polluted client cache");
            assert_eq!(tiles.len(), 4);
            for t in &tiles {
                assert!(t.cache_put.is_none());
                assert_eq!(t.payload, TilePayload::Leaf(LeafPayload::Solid(px)));
            }
            assert_canvas_matches_frame(&out, &frame, meta, 0xA5);
        }

        // 2. Mixed 512x512 frame:
        //    - (0,0) 256x256: wholly solid -> 0 cache slots
        //    - (256,0) 256x256: 2 solid quadrants + 2 complex quadrants -> 1 cache slot, hits on return
        //    - (0,256) 256x256: all 4 complex quadrants -> 1 cache slot, hits on return
        //    - (256,256) 256x256: wholly solid translucent (or solid Xrgb) -> 0 cache slots
        let meta_xrgb = BufferMetadata {
            width: 512,
            height: 512,
            stride: 512 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut mixed = vec![0u8; len];
        for px in mixed.as_chunks_mut::<4>().0 {
            *px = [0x10, 0x20, 0x30, 0xFF];
        }
        fill_ui_text(&mut mixed, 512, tr(256, 0, 128, 128), false);
        fill_smooth_photo(&mut mixed, 512, tr(384, 128, 128, 128), 0xFF);
        fill_ui_text(&mut mixed, 512, tr(0, 256, 256, 256), false);

        let (tiles_m1, mut canvas) = run_full(
            &mixed,
            meta_xrgb,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv),
            Some(&mut cli),
            compressor,
            decompressor,
        );
        assert_eq!(
            srv.occupied_slots(),
            2,
            "only the 2 non-solid tiles should cache"
        );
        assert_eq!(cli.occupied_slots(), 2);
        let n_solid = tiles_m1
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::Leaf(LeafPayload::Solid(_))))
            .count();
        assert_eq!(n_solid, 2);
        assert_canvas_matches_frame(&canvas, &mixed, meta_xrgb, 0xA5);

        // Switch to solid screen (0 slots added), then back to `mixed`:
        // the 2 non-solid tiles hit, the 2 solid tiles emit Solid without touching cache!
        let solid_b = [0xEEu8, 0xDD, 0xCC, 0xFF].repeat(512 * 512);
        let tiles_b = run_inc(
            &solid_b,
            meta_xrgb,
            CompressionMode::Lossless,
            &mut shadow,
            Some(&mut srv),
            Some(&mut cli),
            &mut canvas,
            compressor,
            decompressor,
        );
        assert!(tiles_b.iter().all(|t| t.cache_put.is_none()
            && matches!(t.payload, TilePayload::Leaf(LeafPayload::Solid(_)))));
        assert_eq!(srv.occupied_slots(), 2);
        assert_canvas_matches_frame(&canvas, &solid_b, meta_xrgb, 0xA5);

        let tiles_ret = run_inc(
            &mixed,
            meta_xrgb,
            CompressionMode::Lossless,
            &mut shadow,
            Some(&mut srv),
            Some(&mut cli),
            &mut canvas,
            compressor,
            decompressor,
        );
        let ret_hits = tiles_ret
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
            .count();
        let ret_solids = tiles_ret
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::Leaf(LeafPayload::Solid(_))))
            .count();
        assert_eq!(ret_hits, 2, "both complex + mixed 256x256 tiles must hit");
        assert_eq!(ret_solids, 2, "both solid 256x256 tiles must emit Solid");
        assert_eq!(srv.occupied_slots(), 2);
        assert_canvas_matches_frame(&canvas, &mixed, meta_xrgb, 0xA5);

        // Partial incremental update turning one quadrant of (0,256) solid:
        // emits Solid with cache_put = None and does not allocate a cache slot.
        let mut partial = mixed.clone();
        for y in 256..384 {
            for x in 0..128 {
                let off = (y * 512 + x) * 4;
                partial[off..off + 4].copy_from_slice(&[0x55, 0x66, 0x77, 0xFF]);
            }
        }
        let tiles_part = run_inc(
            &partial,
            meta_xrgb,
            CompressionMode::Lossless,
            &mut shadow,
            Some(&mut srv),
            Some(&mut cli),
            &mut canvas,
            compressor,
            decompressor,
        );
        assert_eq!(tiles_part.len(), 1);
        assert!(tiles_part[0].cache_put.is_none());
        assert_eq!(
            tiles_part[0].payload,
            TilePayload::Leaf(LeafPayload::Solid([0x55, 0x66, 0x77, 0xFF]))
        );
        assert_eq!(srv.occupied_slots(), 2);
        assert_canvas_matches_frame(&canvas, &partial, meta_xrgb, 0xA5);

        // 3. Argb8888 all-opaque & mixed opaque/translucent bit-exact roundtrips
        //    across Lossless & Hybrid, full-frame (cold-fill, warm 2-pass,
        //    no-cache w/ shadow, no-cache w/o shadow), and incremental.
        let meta_argb = BufferMetadata {
            width: 512,
            height: 512,
            stride: 512 * 4,
            format: BufferFormat::Argb8888,
        };
        let mut argb_opaque = vec![0u8; len];
        fill_ui_text(&mut argb_opaque, 512, tr(0, 0, 256, 256), false);
        fill_smooth_photo(&mut argb_opaque, 512, tr(256, 0, 256, 256), 0xFF);
        fill_ui_text(&mut argb_opaque, 512, tr(0, 256, 128, 128), false);
        fill_smooth_photo(&mut argb_opaque, 512, tr(128, 256, 128, 128), 0xFF);
        fill_smooth_photo(&mut argb_opaque, 512, tr(0, 384, 256, 128), 0xFF);
        for y in 256..512 {
            for x in 256..512 {
                let off = (y * 512 + x) * 4;
                argb_opaque[off..off + 4].copy_from_slice(&[0x22, 0x33, 0x44, 0xFF]);
            }
        }
        // Force all alpha bytes to 0xFF.
        for px in argb_opaque.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }

        // Mixed translucent Argb8888: solid translucent, single alpha=0xFE pixel,
        // translucent gradient photo, and opaque text quadrants in the same frame!
        let mut argb_mixed = argb_opaque.clone();
        // (0,0) tile: single pixel with alpha = 0xFE at (127, 127) -> non-opaque!
        argb_mixed[(127 * 512 + 127) * 4 + 3] = 0xFE;
        // (256,0) tile: translucent photo (alpha = 0xA0) in TL, opaque photo elsewhere.
        fill_smooth_photo(&mut argb_mixed, 512, tr(256, 0, 128, 128), 0xA0);
        // (0,256) tile: solid translucent quadrant in TL, photo in TR, opaque text in bottom.
        for y in 256..384 {
            for x in 0..128 {
                let off = (y * 512 + x) * 4;
                argb_mixed[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0x80]);
            }
        }
        // (256,256) tile: wholly solid translucent.
        for y in 256..512 {
            for x in 256..512 {
                let off = (y * 512 + x) * 4;
                argb_mixed[off..off + 4].copy_from_slice(&[0x99, 0xAA, 0xBB, 0x80]);
            }
        }

        let hybrid = CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        };

        for mode in [CompressionMode::Lossless, hybrid] {
            let mut srv_a = ServerTileCache::new();
            let mut cli_a = ClientTileCache::new();
            let mut sh_a = ShadowBuffer::new();

            // (a) Cold-fill opaque Argb8888: verify omitted alpha on wire + exact alpha=0xFF decode.
            let (t_opq, out_opq) = run_full(
                &argb_opaque,
                meta_argb,
                mode,
                Some(&mut sh_a),
                Some(&mut srv_a),
                Some(&mut cli_a),
                compressor,
                decompressor,
            );
            for t in &t_opq {
                let check_leaf = |leaf: &LeafPayload| match leaf {
                    LeafPayload::Solid(px) => assert_eq!(px[3], 0xFF),
                    LeafPayload::Palette { has_alpha, .. } => assert!(!has_alpha),
                    LeafPayload::AosZstd { alpha, .. } | LeafPayload::Jpeg { alpha, .. } => {
                        assert_eq!(*alpha, AlphaChannel::Omitted);
                    },
                };
                match &t.payload {
                    TilePayload::Leaf(l) => check_leaf(l),
                    TilePayload::Split(subs) => {
                        for s in subs {
                            check_leaf(&s.payload);
                        }
                    },
                    TilePayload::CacheHit(_) => {},
                }
            }
            if mode == CompressionMode::Lossless {
                assert_eq!(out_opq, argb_opaque);
            } else {
                assert!(out_opq.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));
            }

            // (b) Warm 2-pass mixed translucent Argb8888.
            let (_, out_mix) = run_full(
                &argb_mixed,
                meta_argb,
                mode,
                Some(&mut sh_a),
                Some(&mut srv_a),
                Some(&mut cli_a),
                compressor,
                decompressor,
            );
            if mode == CompressionMode::Lossless {
                assert_eq!(out_mix, argb_mixed);
            } else {
                // Exact lossless alpha channel on every single pixel even in Hybrid mode!
                for (got, exp) in out_mix
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(argb_mixed.as_chunks::<4>().0.iter())
                {
                    assert_eq!(got[3], exp[3], "Hybrid Argb alpha mismatch");
                }
            }

            // (c) Incremental transition mixed -> opaque -> mixed.
            let mut canv_a = out_mix;
            run_inc(
                &argb_opaque,
                meta_argb,
                mode,
                &mut sh_a,
                Some(&mut srv_a),
                Some(&mut cli_a),
                &mut canv_a,
                compressor,
                decompressor,
            );
            if mode == CompressionMode::Lossless {
                assert_eq!(canv_a, argb_opaque);
            } else {
                assert!(canv_a.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));
            }
            run_inc(
                &argb_mixed,
                meta_argb,
                mode,
                &mut sh_a,
                Some(&mut srv_a),
                Some(&mut cli_a),
                &mut canv_a,
                compressor,
                decompressor,
            );
            if mode == CompressionMode::Lossless {
                assert_eq!(canv_a, argb_mixed);
            } else {
                for (got, exp) in canv_a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(argb_mixed.as_chunks::<4>().0.iter())
                {
                    assert_eq!(got[3], exp[3]);
                }
            }

            // (d) No-cache with shadow (`copy_and_scan_rect_to_shadow`) and without shadow.
            let mut sh_nc = ShadowBuffer::new();
            let (_, out_nc_sh) = run_full(
                &argb_opaque,
                meta_argb,
                mode,
                Some(&mut sh_nc),
                None,
                None,
                compressor,
                decompressor,
            );
            let (_, out_nc_mix) = run_full(
                &argb_mixed,
                meta_argb,
                mode,
                Some(&mut sh_nc),
                None,
                None,
                compressor,
                decompressor,
            );
            let (_, out_nc_nosh) = run_full(
                &argb_mixed,
                meta_argb,
                mode,
                None,
                None,
                None,
                compressor,
                decompressor,
            );
            if mode == CompressionMode::Lossless {
                assert_eq!(out_nc_sh, argb_opaque);
                assert_eq!(out_nc_mix, argb_mixed);
                assert_eq!(out_nc_nosh, argb_mixed);
            } else {
                assert!(out_nc_sh.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));
                for (got, exp) in out_nc_mix
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(argb_mixed.as_chunks::<4>().0.iter())
                {
                    assert_eq!(got[3], exp[3]);
                }
                for (got, exp) in out_nc_nosh
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(argb_mixed.as_chunks::<4>().0.iter())
                {
                    assert_eq!(got[3], exp[3]);
                }
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_client_tile_cache_evict_resync_capacity_retention_and_rss_cap() {
    use crate::serialization::framing::CacheHitRegion;

    // Tight 4 MiB L1 budget (`16 x 256 KiB` tiles) so we can verify L1
    // per-worker 256 KiB buffer recycling, LRU eviction, in-band reset
    // retention, `clear()` full release, and strict `l1_capacity_bytes <= l1_budget`.
    let l1_budget = 4 * 1024 * 1024;
    let l2_cfg = TileCacheConfig::new(8 * 1024 * 1024, 1024).unwrap();
    let mut cli = ClientTileCache::with_budgets(l1_budget, l2_cfg);
    let rect_256 = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let rect_128 = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };
    let rect_160 = TileRect {
        x: 0,
        y: 0,
        w: 160,
        h: 256,
    };

    let put_l2 = |cli: &mut ClientTileCache, slot_id: u32, rect: TileRect, px: [u8; 4]| {
        cli.commit_frame_s3fifo(
            &[],
            vec![Some(tile_cache::FramePut {
                put: CachePut::small(slot_id),
                rect,
                payload: TilePayload::Leaf(LeafPayload::Jpeg {
                    quality: JpegQuality::DEFAULT,
                    data: px.to_vec(),
                    alpha: AlphaChannel::Omitted,
                }),
            })],
            false,
        )
        .unwrap();
    };

    let promote_l1 =
        |cli: &mut ClientTileCache, worker_idx: usize, slot_id: u32, rect: TileRect, px: Vec4u8| {
            let hit_raw = CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            }
            .to_u24()
            .unwrap()
                + 1;
            let hit_refs = [AtomicU32::new(hit_raw)];
            let plan = cli
                .prepare_step2_hits(&hit_refs, &[rect], &[], false)
                .unwrap();
            assert_eq!(plan.l1_promote_jobs.len(), 1);
            let job = plan.l1_promote_jobs[0];
            {
                let (sync_l1, _) = cli.step2_views();
                // SAFETY: Exclusive single-threaded ownership of `job.l1_idx`.
                let mut claimed = unsafe { sync_l1.claim_l1_slot(worker_idx, job) };
                {
                    let mut sv = claimed.pixels_spare_view_mut();
                    for ry in 0..sv.height() {
                        let row = sv.row_mut(ry);
                        // SAFETY: `STREAM = false` requires no extra alignment.
                        unsafe { ScalarKernel.splat_row::<false>(row, px) };
                    }
                }
                // SAFETY: Every pixel in `rect` was initialized above.
                let _ = unsafe { claimed.commit() };
            }
            cli.finalize_step2_promotions(&plan.l1_promote_jobs);
        };

    // 1. Lazy growth: cold `CachePut` populates L2 only with 0 L1 capacity.
    put_l2(&mut cli, 10, rect_256, [1, 2, 3, 0xFF]);
    put_l2(&mut cli, 11, rect_256, [7, 8, 9, 0xFF]);
    put_l2(&mut cli, 12, rect_128, [9, 8, 7, 0xFF]);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);

    // Promote slots 10 (worker 0), 11 (worker 1), and 12 (worker 0) into L1.
    promote_l1(&mut cli, 0, 10, rect_256, Vec4u8(1, 2, 3, 0xFF));
    promote_l1(&mut cli, 1, 11, rect_256, Vec4u8(7, 8, 9, 0xFF));
    promote_l1(&mut cli, 0, 12, rect_128, Vec4u8(9, 8, 7, 0xFF));
    let (ptr10, cap10) = cli.l1_slot_buf_info(10).unwrap();
    let (ptr11, cap11) = cli.l1_slot_buf_info(11).unwrap();
    let (ptr12, cap12) = cli.l1_slot_buf_info(12).unwrap();
    assert_eq!(cap10, 256 * 256);
    assert_eq!(cap11, 256 * 256);
    assert_eq!(cap12, 128 * 128);
    assert_eq!(cli.l1_capacity_bytes(), (2 * 256 * 256 + 128 * 128) * 4);

    // 2. In-band reset retains L1 capacity and returns each 256 KiB buffer
    //    to its owning worker's recycle shard (preserving worker L2/L3
    //    affinity even when slot IDs swap).
    cli.apply_header_ops(Some(l2_cfg)).unwrap();
    assert_eq!(cli.occupied_slots(), 0);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);
    assert_eq!(cli.l1_capacity_bytes(), (2 * 256 * 256 + 128 * 128) * 4);

    put_l2(&mut cli, 20, rect_256, [10, 11, 12, 0xFF]);
    put_l2(&mut cli, 21, rect_256, [13, 14, 15, 0xFF]);
    promote_l1(&mut cli, 1, 20, rect_256, Vec4u8(10, 11, 12, 0xFF));
    promote_l1(&mut cli, 0, 21, rect_256, Vec4u8(13, 14, 15, 0xFF));
    assert_eq!(
        cli.l1_slot_buf_info(20),
        Some((ptr11, cap11)),
        "worker 1 must reclaim its own L2-hot 256 KiB buffer on a new slot"
    );
    assert_eq!(
        cli.l1_slot_buf_info(21),
        Some((ptr10, cap10)),
        "worker 0 must reclaim its own L2-hot 256 KiB buffer on a new slot"
    );
    let _ = (ptr12, cap12);

    // 3. `ClientTileCache::clear()` releases ALL backing memory (even after
    //    an in-band reset already emptied occupied slots).
    cli.reset_in_band(l2_cfg).unwrap();
    assert!(cli.l1_capacity_bytes() > 0);
    cli.clear();
    assert_eq!(cli.occupied_slots(), 0);
    assert_eq!(cli.used_bytes(), 0);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);

    // 4. L1 LRU eviction + capacity cap enforcement across mixed tile sizes
    //    (`128x128`, `160x256`, `256x256`): total `l1_used_bytes` and
    //    `l1_capacity_bytes` MUST strictly stay `<= l1_budget` at every step.
    for s in 0u32..32 {
        let rect = match s % 3 {
            0 => rect_256,
            1 => rect_160,
            _ => rect_128,
        };
        put_l2(&mut cli, s, rect, [s as u8, 0x22, 0x33, 0xFF]);
        promote_l1(
            &mut cli,
            (s as usize) % 4,
            s,
            rect,
            Vec4u8(s as u8, 0x22, 0x33, 0xFF),
        );
        assert!(cli.l1_used_bytes() <= l1_budget);
        assert!(
            cli.l1_capacity_bytes() <= l1_budget,
            "l1_capacity_bytes {} exceeded l1_budget {l1_budget} after slot {s}",
            cli.l1_capacity_bytes()
        );
    }

    cli.clear();
    assert_eq!(cli.l1_capacity_bytes(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_direct_cold_fill_concurrent_dedup_hybrid_disconnect_and_overflow() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };

        // 1. Concurrent direct cold-fill with Hybrid lossless promotion:
        //    text tiles & text quadrants promote to Lossless, photo JPEG
        //    tiles remain Lossy, solid tiles allocate 0 slots, and duplicate
        //    tiles deduplicate intra-frame.
        let width = 768usize;
        let height = 512usize;
        let stride = width * 4;
        let len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mut frame = vec![0u8; len];
        // (0,0): UI text 256x256 (promotes Lossless)
        fill_ui_text(&mut frame, width, tr(0, 0, 256, 256), false);
        // (256,0): exact duplicate of (0,0) -> intra-frame CacheHit!
        for y in 0..256 {
            let row = y * stride;
            let copy: Vec<u8> = frame[row..row + 256 * 4].to_vec();
            frame[row + 256 * 4..row + 512 * 4].copy_from_slice(&copy);
        }
        // (512,0): wholly solid -> 0 cache slots!
        for y in 0..256 {
            for x in 512..768 {
                let off = y * stride + x * 4;
                frame[off..off + 4].copy_from_slice(&[0x20, 0x40, 0x60, 0xFF]);
            }
        }
        // (0,256): pure smooth photo -> JPEG (stays Lossy)
        fill_smooth_photo(&mut frame, width, tr(0, 256, 256, 256), 0xFF);
        // (256,256): mixed Split (TL text promotes Lossless, rest photo JPEG)
        fill_ui_text(&mut frame, width, tr(256, 256, 128, 128), false);
        fill_smooth_photo(&mut frame, width, tr(384, 256, 128, 128), 0xFF);
        fill_smooth_photo(&mut frame, width, tr(256, 384, 256, 128), 0xFF);
        // (512,256): unique UI text
        fill_ui_text(&mut frame, width, tr(512, 256, 256, 256), false);
        frame[(260 * width + 520) * 4] ^= 0x7F;

        let hybrid = CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        };
        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0xAAu8; len];

        let send_recv = |f: &[u8],
                         full: bool,
                         mode: CompressionMode,
                         sh: &mut ShadowBuffer,
                         srv: &mut ServerTileCache,
                         cli: &mut ClientTileCache,
                         canv: &mut [u8],
                         comp: &mut ShardingCompressor,
                         decomp: &mut ShardingDecompressor|
         -> (RawBufferHeader, Vec<CompressedTile>) {
            let p = f.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut st = None;
            if full {
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(11),
                    meta,
                    mode,
                    Some(sh),
                    Some(srv),
                    comp,
                    |s| st = Some(s),
                );
            } else {
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(11),
                    meta,
                    mode,
                    None,
                    sh,
                    Some(srv),
                    comp,
                    |s| st = Some(s),
                );
            }
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let hdr = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: hdr.clone(),
                tiles: rx,
            })
            .unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canv, Some(cli)).unwrap();
            (hdr, tiles)
        };

        let (_, tiles_cold) = send_recv(
            &frame,
            true,
            hybrid,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        // 6 base tiles: 1 solid (0 slots), 2 identical text (1 slot + 1 hit),
        // 1 photo, 1 split, 1 unique text -> exactly 4 slots!
        assert_eq!(srv.occupied_slots(), 4);
        assert_eq!(cli.occupied_slots(), 4);
        assert_eq!(
            tiles_cold
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
                .count(),
            1
        );
        assert_eq!(
            tiles_cold
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::Leaf(LeafPayload::Solid(_))))
                .count(),
            1
        );

        // Switch to solid screen (no cache pollution), then return in
        // Lossless mode: promoted text tiles & promoted Split TL quadrant
        // MUST hit, while JPEG photo tile MUST miss and decode bit-exact!
        let solid_bg = [0x10u8, 0x10, 0x10, 0xFF].repeat(width * height);
        send_recv(
            &solid_bg,
            false,
            CompressionMode::Lossless,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let (hdr_ll, tiles_ll) = send_recv(
            &frame,
            false,
            CompressionMode::Lossless,
            &mut shadow,
            &mut srv,
            &mut cli,
            &mut canvas,
            compressor,
            decompressor,
        );
        let hit_rects: Vec<TileRect> = tiles_ll
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
            .map(|t| hdr_ll.tile_rects[t.tile_idx as usize])
            .collect();
        assert!(hit_rects.contains(&tr(0, 0, 256, 256)));
        assert!(hit_rects.contains(&tr(256, 0, 256, 256)));
        assert!(hit_rects.contains(&tr(512, 256, 256, 256)));
        assert!(hit_rects.contains(&tr(256, 256, 128, 128)));
        assert!(!hit_rects.contains(&tr(0, 256, 256, 256)));
        assert_canvas_matches_frame(&canvas, &frame, meta, 0);

        // 2. Early disconnect mid-cold-fill resets `ServerTileCache` and
        //    marks `reset_tile_cache = true` on the next frame while still
        //    completely initializing `shadow`.
        let mut srv_disc = ServerTileCache::new();
        let mut sh_disc = ShadowBuffer::new();
        {
            let p = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(11),
                meta,
                CompressionMode::Lossless,
                Some(&mut sh_disc),
                Some(&mut srv_disc),
                compressor,
                drop,
            );
        }
        assert_eq!(sh_disc.as_slice(), frame.as_slice());
        assert_eq!(srv_disc.occupied_slots(), 0);
        assert_eq!(srv_disc.used_bytes(), 0);
        let mut cli_disc = ClientTileCache::new();
        let (hdr_after_disc, _) = send_recv(
            &frame,
            true,
            CompressionMode::Lossless,
            &mut sh_disc,
            &mut srv_disc,
            &mut cli_disc,
            &mut canvas,
            compressor,
            decompressor,
        );
        assert_eq!(
            hdr_after_disc.reset_tile_cache,
            Some(TileCacheConfig::DEFAULT),
            "first frame after mid-cold-fill disconnect must set reset_tile_cache = Some(DEFAULT)"
        );
        assert_canvas_matches_frame(&canvas, &frame, meta, 0);

        // 3. Direct cold-fill overflow: > `max_frame_puts` cleanly returns
        //    `TileCacheAction::Uncached`, and committing tiles that exceed
        //    `l2_budget_bytes` cleanly enforces the S3-FIFO byte cap.
        let cfg_small = TileCacheConfig::new(4096, 20).unwrap();
        let mut srv_overflow = ServerTileCache::with_config(cfg_small);
        let mut dedup = srv_overflow.take_cold_fill_dedup(cfg_small.max_frame_puts());
        let r16 = tr(0, 0, 16, 16);
        let mut puts = 0usize;
        let mut uncached = 0usize;
        for i in 0..(cfg_small.max_frame_puts() + 8) {
            let mut h = [0u8; 16];
            h[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            match dedup.claim_tile(r16, h, None, false, TileQuality::Lossless) {
                TileCacheAction::Put(_) => puts += 1,
                TileCacheAction::Uncached => uncached += 1,
                other => panic!("unexpected action {other:?}"),
            }
        }
        assert_eq!(puts, cfg_small.max_frame_puts());
        assert_eq!(uncached, 8);
        assert_eq!(dedup.allocated_slots(), cfg_small.max_frame_puts());

        let mut srv_bytes = ServerTileCache::with_config(cfg_small);
        let mut dedup_bytes = srv_bytes.take_cold_fill_dedup(10);
        let mut rects = Vec::new();
        let mut outcomes = Vec::new();
        for i in 0..10u32 {
            let mut h = [0u8; 16];
            h[..8].copy_from_slice(&(u64::from(i) + 10_000).to_le_bytes());
            let TileCacheAction::Put(put) =
                dedup_bytes.claim_tile(r16, h, None, false, TileQuality::Lossless)
            else {
                panic!("expected Put for unique tile {i}");
            };
            rects.push(r16);
            outcomes.push(tile_cache::ColdTileOutcome::Put {
                put,
                hash: h,
                sub_quads: None,
                l2_bytes: 1024,
                promo_mask: 0,
            });
        }
        srv_bytes.commit_cold_fill(
            dedup_bytes,
            &rects,
            &outcomes,
            false,
            CompressionMode::Lossless,
        );
        assert_eq!(srv_bytes.occupied_slots(), 4);
        assert_eq!(srv_bytes.used_bytes(), 4096);
    });
}
#[test]
fn test_s3fifo_step2_l1_zero_and_deferred_hits_miri_safe() {
    // Pure-Rust Miri-safe test covering Step-2 `L1 = 0` direct decode
    // (full tile, `128x128` quadrant on `Split` parent, `128x128` quadrant
    // on `Leaf` parent via `state.quad_scratch_pixels`) AND `L1 > 0`
    // `deferred_same_slot_hits` when multiple tiles hit the same newly
    // promoted L2 slot in one frame.
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    // Under Miri, use minimal 4-quadrant splittable dimensions (`132x132` ->
    // `128x128`, `4x128`, `128x4`, `4x4`) to exercise the exact same Step-2
    // `L1 = 0` and deferred same-slot promotion paths ~4x faster.
    let dim = if cfg!(miri) { 132usize } else { 256usize };
    let rem_dim = dim - 128;
    let meta = BufferMetadata {
        width: dim as i32,
        height: dim as i32,
        stride: (dim * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let full_rect = TileRect {
        x: 0,
        y: 0,
        w: dim as u32,
        h: dim as u32,
    };
    let q0 = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };
    let q1 = TileRect {
        x: 128,
        y: 0,
        w: rem_dim as u32,
        h: 128,
    };
    let q2 = TileRect {
        x: 0,
        y: 128,
        w: 128,
        h: rem_dim as u32,
    };
    let q3 = TileRect {
        x: 128,
        y: 128,
        w: rem_dim as u32,
        h: rem_dim as u32,
    };
    let px_leaf = [0x12, 0x34, 0x56, 0xFF];
    let px_q = [
        [0x10, 0x20, 0x30, 0xFF],
        [0x40, 0x50, 0x60, 0xFF],
        [0x70, 0x80, 0x90, 0xFF],
        [0xA0, 0xB0, 0xC0, 0xFF],
    ];
    let split_payload = TilePayload::Split(vec![
        SubTile {
            rect: q0,
            payload: LeafPayload::Solid(px_q[0]),
        },
        SubTile {
            rect: q1,
            payload: LeafPayload::Solid(px_q[1]),
        },
        SubTile {
            rect: q2,
            payload: LeafPayload::Solid(px_q[2]),
        },
        SubTile {
            rect: q3,
            payload: LeafPayload::Solid(px_q[3]),
        },
    ]);

    let decode_frame = |decomp: &mut ShardingDecompressor,
                        cli: &mut ClientTileCache,
                        tile_rects: Vec<TileRect>,
                        tiles: Vec<CompressedTile>,
                        out: &mut [u8]| {
        let (tx, rx) = crossbeam_channel::unbounded();
        for t in tiles {
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let stream = CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 0,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects,
            },
            tiles: rx,
        };
        let validated = ValidatedTileStream::new(stream).unwrap();
        decompress_and_unfilter_streaming(validated, decomp, out, Some(cli)).unwrap();
    };

    // 1. L1 = 0: populate slot 0 (Solid Leaf) and slot 1 (Split) via L2 puts,
    //    then hit full slot 0 + all 4 quadrants (2 from Split slot 1, 2 from Leaf slot 0).
    let cfg = TileCacheConfig::new(1024 * 1024, 64).unwrap();
    let mut cli_l1_zero = ClientTileCache::with_budgets(0, cfg);
    let mut out = vec![0u8; dim * dim * 4];
    decode_frame(
        &mut decomp,
        &mut cli_l1_zero,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(0)),
            payload: TilePayload::Leaf(LeafPayload::Solid(px_leaf)),
        }],
        &mut out,
    );
    decode_frame(
        &mut decomp,
        &mut cli_l1_zero,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(1)),
            payload: split_payload,
        }],
        &mut out,
    );
    assert_eq!(cli_l1_zero.occupied_slots(), 2);
    assert_eq!(cli_l1_zero.l1_occupied_slots(), 0);
    assert_eq!(cli_l1_zero.l1_capacity_bytes(), 0);

    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli_l1_zero,
        vec![q0, q1, q2, q3],
        vec![
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 1,
                    region: CacheHitRegion::TopLeft,
                }),
            },
            CompressedTile {
                tile_idx: 1,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 0,
                    region: CacheHitRegion::TopRight,
                }),
            },
            CompressedTile {
                tile_idx: 2,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 1,
                    region: CacheHitRegion::BottomLeft,
                }),
            },
            CompressedTile {
                tile_idx: 3,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 0,
                    region: CacheHitRegion::BottomRight,
                }),
            },
        ],
        &mut out,
    );
    assert_eq!(cli_l1_zero.l1_occupied_slots(), 0);
    assert_eq!(cli_l1_zero.l1_used_bytes(), 0);
    assert_eq!(cli_l1_zero.l1_capacity_bytes(), 0);
    let mut exp_top_row = vec![0u8; dim * 4];
    for x in 0..dim {
        let px = if x < 128 { px_q[0] } else { px_leaf };
        exp_top_row[x * 4..x * 4 + 4].copy_from_slice(&px);
    }
    let mut exp_bot_row = vec![0u8; dim * 4];
    for x in 0..dim {
        let px = if x < 128 { px_q[2] } else { px_leaf };
        exp_bot_row[x * 4..x * 4 + 4].copy_from_slice(&px);
    }
    for y in 0..dim {
        let exp = if y < 128 { &exp_top_row } else { &exp_bot_row };
        assert_eq!(&out[y * dim * 4..(y + 1) * dim * 4], exp.as_slice());
    }

    // 2. L1 > 0: two distinct quadrant hits targeting the SAME cold-L1 slot 0
    //    in one frame exercise `l1_promote_jobs` + `deferred_same_slot_hits`
    //    and promote slot 0 once cleanly (using a pure-Rust Miri-safe raw
    //    `AosZstd` payload so L1 admission is exercised).
    let mut cli_l1 = ClientTileCache::with_budgets(1024 * 1024, cfg);
    let bgr_px = [
        px_leaf[0].wrapping_sub(px_leaf[1]),
        px_leaf[1],
        px_leaf[2].wrapping_sub(px_leaf[1]),
    ];
    let bgr_row = bgr_px.repeat(dim);
    let mut raw_bgr = vec![0u8; dim * dim * 3];
    for row in raw_bgr.chunks_exact_mut(dim * 3) {
        row.copy_from_slice(&bgr_row);
    }
    decode_frame(
        &mut decomp,
        &mut cli_l1,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(0)),
            payload: TilePayload::Leaf(LeafPayload::AosZstd {
                predictors: vec![0u8; dim.div_ceil(4)],
                color: EncodedBytes::Uncompressed(raw_bgr),
                alpha: AlphaChannel::Omitted,
            }),
        }],
        &mut out,
    );
    assert_eq!(cli_l1.l1_occupied_slots(), 0);
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli_l1,
        vec![q0, q3],
        vec![
            CompressedTile {
                tile_idx: 0,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 0,
                    region: CacheHitRegion::TopLeft,
                }),
            },
            CompressedTile {
                tile_idx: 1,
                cache_put: None,
                payload: TilePayload::CacheHit(CacheHitRef {
                    slot_id: 0,
                    region: CacheHitRegion::BottomRight,
                }),
            },
        ],
        &mut out,
    );
    assert_eq!(cli_l1.l1_occupied_slots(), 1);
    assert_eq!(cli_l1.l1_used_bytes(), dim * dim * 4);
    assert_eq!(&out[0..4], &px_leaf);
    let q3_off = (128 * dim + 128) * 4;
    assert_eq!(&out[q3_off..q3_off + 4], &px_leaf);
}

#[test]
fn test_client_l1_skip_palette_quadrant_split_and_budget_miri_safe() {
    use crate::serialization::framing::CacheHitRegion;
    use crate::serialization::framing::SubTile;

    // Pure-Rust Miri-safe test covering:
    // 1. Full `Leaf(Palette)` hits (1/2/4/8-bpp raw) & `Leaf(Solid)` skip L1.
    // 2. Quadrant `CacheHitRegion` hits on `Leaf(Palette)` still promote to L1.
    // 3. All-`Palette`/`Solid` `Split` tiles skip L1 on both `Full` and quadrant
    //    hits, while mixed `Split` (`Palette` + `AosZstd`) promotes to L1.
    // 4. Under tight L1 (1 x 256 KiB slot), warm `AosZstd` stays resident in L1
    //    while repeated `Palette` hits decode directly without evicting it.
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    // Under Miri, use minimal 4-quadrant splittable dimensions (`132x132` ->
    // `128x128`, `4x128`, `128x4`, `4x4`) to exercise the exact same Step-2
    // `L1 = 0` and deferred same-slot promotion paths ~4x faster.
    let dim = if cfg!(miri) { 132usize } else { 256usize };
    let rem_dim = dim - 128;
    let meta = BufferMetadata {
        width: dim as i32,
        height: dim as i32,
        stride: (dim * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let full_rect = TileRect {
        x: 0,
        y: 0,
        w: dim as u32,
        h: dim as u32,
    };
    let q0 = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };
    let q1 = TileRect {
        x: 128,
        y: 0,
        w: rem_dim as u32,
        h: 128,
    };
    let q2 = TileRect {
        x: 0,
        y: 128,
        w: 128,
        h: rem_dim as u32,
    };
    let q3 = TileRect {
        x: 128,
        y: 128,
        w: rem_dim as u32,
        h: rem_dim as u32,
    };

    let decode_frame = |decomp: &mut ShardingDecompressor,
                        cli: &mut ClientTileCache,
                        rects: Vec<TileRect>,
                        tiles: Vec<CompressedTile>,
                        out: &mut [u8]| {
        let (tx, rx) = crossbeam_channel::bounded(tiles.len().max(1));
        for t in tiles {
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let stream = CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 0,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: rects,
            },
            tiles: rx,
        };
        let validated = ValidatedTileStream::new(stream).unwrap();
        decompress_and_unfilter_streaming(validated, decomp, out, Some(cli)).unwrap();
    };

    // Helper: 1-bpp 2-color raw palette payload for `w x h`.
    let make_pal1_leaf = |c0: [u8; 3], c1: [u8; 3], w: usize, h: usize, byte_pat: u8| {
        let mut palette = Vec::with_capacity(6);
        palette.extend_from_slice(&c0);
        palette.extend_from_slice(&c1);
        LeafPayload::Palette {
            has_alpha: false,
            palette,
            data: EncodedBytes::Uncompressed(vec![byte_pat; (w * h).div_ceil(8)]),
        }
    };
    let make_raw_aos = |c: [u8; 3], w: usize, h: usize| {
        let px = [c[0].wrapping_sub(c[1]), c[1], c[2].wrapping_sub(c[1])];
        let row = px.repeat(w);
        let mut color = vec![0u8; w * h * 3];
        for dst_row in color.chunks_exact_mut(w * 3) {
            dst_row.copy_from_slice(&row);
        }
        LeafPayload::AosZstd {
            predictors: vec![0u8; h.div_ceil(4)],
            color: EncodedBytes::Uncompressed(color),
            alpha: AlphaChannel::Omitted,
        }
    };

    // Tight 1-tile L1 budget: holds at most ONE `dim x dim` tile.
    let l1_one_tile = dim * dim * 4;
    let cfg = TileCacheConfig::new(8 * 1024 * 1024, 64).unwrap();
    let mut cli = ClientTileCache::with_budgets(l1_one_tile, cfg);
    let mut out = vec![0u8; dim * dim * 4];

    let pal_c0 = [0x10, 0x20, 0x30];
    let pal_c1 = [0xE0, 0xD0, 0xC0];
    let aos_c = [0x44, 0x55, 0x66];
    let solid_px = [0x99, 0x88, 0x77, 0xFF];

    // Put slot 0 = Leaf(Palette 1-bpp, alternating 0/1 pixels via 0xAA),
    // slot 1 = Leaf(AosZstd), slot 2 = Split(all Palette/Solid),
    // slot 3 = Split(mixed Palette + AosZstd), slot 4 = Leaf(Solid).
    let put_slots: [(u32, TilePayload); 5] = [
        (
            0,
            TilePayload::Leaf(make_pal1_leaf(pal_c0, pal_c1, dim, dim, 0xAA)),
        ),
        (1, TilePayload::Leaf(make_raw_aos(aos_c, dim, dim))),
        (
            2,
            TilePayload::Split(vec![
                SubTile {
                    rect: q0,
                    payload: if cfg!(miri) {
                        LeafPayload::Solid([pal_c0[0], pal_c0[1], pal_c0[2], 0xFF])
                    } else {
                        make_pal1_leaf(pal_c0, pal_c1, 128, 128, 0x00)
                    },
                },
                SubTile {
                    rect: q1,
                    payload: LeafPayload::Solid(solid_px),
                },
                SubTile {
                    rect: q2,
                    payload: make_pal1_leaf(pal_c0, pal_c1, 128, rem_dim, 0xFF),
                },
                SubTile {
                    rect: q3,
                    payload: LeafPayload::Solid([0x12, 0x34, 0x56, 0xFF]),
                },
            ]),
        ),
        (
            3,
            TilePayload::Split(vec![
                SubTile {
                    rect: q0,
                    payload: if cfg!(miri) {
                        LeafPayload::Solid([pal_c0[0], pal_c0[1], pal_c0[2], 0xFF])
                    } else {
                        make_pal1_leaf(pal_c0, pal_c1, 128, 128, 0x00)
                    },
                },
                SubTile {
                    rect: q1,
                    payload: make_raw_aos(aos_c, rem_dim, 128),
                },
                SubTile {
                    rect: q2,
                    payload: LeafPayload::Solid(solid_px),
                },
                SubTile {
                    rect: q3,
                    payload: make_pal1_leaf(pal_c0, pal_c1, rem_dim, rem_dim, 0xFF),
                },
            ]),
        ),
        (4, TilePayload::Leaf(LeafPayload::Solid(solid_px))),
    ];
    for (slot_id, payload) in put_slots {
        decode_frame(
            &mut decomp,
            &mut cli,
            vec![full_rect],
            vec![CompressedTile {
                tile_idx: 0,
                cache_put: Some(CachePut::small(slot_id)),
                payload,
            }],
            &mut out,
        );
    }
    assert_eq!(cli.occupied_slots(), 5);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);

    // Full hit on AosZstd (slot 1) promotes into the single 256 KiB L1 slot.
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 1,
                region: CacheHitRegion::Full,
            }),
        }],
        &mut out,
    );
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), l1_one_tile);
    assert!(cli.l2_slot_state(1).unwrap().2);
    assert_eq!(&out[0..4], &[0x44, 0x55, 0x66, 0xFF]);

    // Full hits on Leaf(Palette) (slot 0), Split(all-Palette/Solid) (slot 2),
    // quadrant hit on Split(all-Palette/Solid) (slot 2), and Leaf(Solid) (slot 4)
    // must all decode bit-exactly WITHOUT touching L1 or evicting slot 1!
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::Full,
            }),
        }],
        &mut out,
    );
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), l1_one_tile);
    assert!(
        !cli.l2_slot_state(0).unwrap().2,
        "full Palette hit must skip L1"
    );
    assert!(
        cli.l2_slot_state(1).unwrap().2,
        "warm AosZstd L1 slot must not be evicted"
    );
    assert_eq!(&out[0..4], &[0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(&out[4..8], &[0xE0, 0xD0, 0xC0, 0xFF]);

    // All-Palette/Solid Split (slot 2): both Full and quadrant hits skip L1.
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 2,
                region: CacheHitRegion::Full,
            }),
        }],
        &mut out,
    );
    assert!(
        !cli.l2_slot_state(2).unwrap().2,
        "all-Palette Split Full hit must skip L1"
    );
    assert!(cli.l2_slot_state(1).unwrap().2);
    assert_eq!(&out[0..4], &[0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(&out[128 * 4..128 * 4 + 4], &solid_px);
    assert_eq!(
        &out[(128 * dim) * 4..(128 * dim) * 4 + 4],
        &[0xE0, 0xD0, 0xC0, 0xFF]
    );

    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![q2],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 2,
                region: CacheHitRegion::BottomLeft,
            }),
        }],
        &mut out,
    );
    assert!(
        !cli.l2_slot_state(2).unwrap().2,
        "all-Palette Split quadrant hit must skip L1"
    );
    assert!(cli.l2_slot_state(1).unwrap().2);
    assert_eq!(
        &out[(128 * dim) * 4..(128 * dim) * 4 + 4],
        &[0xE0, 0xD0, 0xC0, 0xFF]
    );

    // Leaf(Solid) (slot 4): skips L1 on both Full and quadrant hits.
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![q1],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 4,
                region: CacheHitRegion::TopRight,
            }),
        }],
        &mut out,
    );
    assert!(!cli.l2_slot_state(4).unwrap().2, "Solid hit must skip L1");
    assert!(cli.l2_slot_state(1).unwrap().2);
    assert_eq!(&out[128 * 4..128 * 4 + 4], &solid_px);

    // Quadrant hit on Leaf(Palette) (slot 0) DOES promote to L1 (evicting slot 1
    // under the 1-tile L1 budget) to avoid full-tile scratch decode.
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![q3],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::BottomRight,
            }),
        }],
        &mut out,
    );
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), l1_one_tile);
    assert!(
        cli.l2_slot_state(0).unwrap().2,
        "quadrant hit on Leaf(Palette) promotes to L1"
    );
    assert!(!cli.l2_slot_state(1).unwrap().2);
    let q3_off = (128 * dim + 128) * 4;
    assert_eq!(&out[q3_off..q3_off + 4], &[0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(&out[q3_off + 4..q3_off + 8], &[0xE0, 0xD0, 0xC0, 0xFF]);

    // Mixed Split (slot 3, containing an AosZstd quadrant) promotes to L1.
    out.fill(0);
    decode_frame(
        &mut decomp,
        &mut cli,
        vec![full_rect],
        vec![CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 3,
                region: CacheHitRegion::Full,
            }),
        }],
        &mut out,
    );
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), l1_one_tile);
    assert!(
        cli.l2_slot_state(3).unwrap().2,
        "mixed Split must promote to L1"
    );
    assert_eq!(&out[128 * 4..128 * 4 + 4], &[0x44, 0x55, 0x66, 0xFF]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_client_l1_skips_encoded_palette_tiles_and_keeps_lockstep() {
    // End-to-end test encoding real 1/2/4/8-bpp Palette + AosZstd tiles
    // through `ServerTileCache` / `ClientTileCache` across repeated returns,
    // verifying bit-exact roundtrip, exact L1 slot/byte accounting (only
    // AosZstd promotes), and deterministic L2 S3-FIFO lockstep.
    with_test_codec(|compressor, decompressor| {
        let width = 512usize;
        let height = 512usize;
        let stride = width * 4;
        let len = width * height * 4;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        // 4 tiles in 512x512:
        // (0,0): 1-bpp Palette (2 colors)
        // (1,0): 4-bpp Palette (16 colors)
        // (0,1): 8-bpp Palette (128 colors)
        // (1,1): AosZstd (>256 unique colors)
        let mut frame_a = vec![0xFFu8; len];
        for y in 0..height {
            for x in 0..width {
                let off = (y * width + x) * 4;
                let px = match (x >= 256, y >= 256) {
                    (false, false) => {
                        if (x + y) & 1 == 0 {
                            [10, 20, 30, 0xFF]
                        } else {
                            [220, 210, 200, 0xFF]
                        }
                    },
                    (true, false) => {
                        let c = ((x * 3 + y) & 0x0F) as u8;
                        [c * 15, c * 11, 250 - c * 14, 0xFF]
                    },
                    (false, true) => {
                        let c = ((x * 5 + y * 3) & 0x7F) as u8;
                        [c.wrapping_mul(2), c.wrapping_mul(3), 255 - c, 0xFF]
                    },
                    (true, true) => [
                        (x as u8).wrapping_mul(3).wrapping_add(y as u8),
                        (y as u8).wrapping_mul(5).wrapping_add((x >> 1) as u8),
                        ((x ^ y) as u8).wrapping_mul(7),
                        0xFF,
                    ],
                };
                frame_a[off..off + 4].copy_from_slice(&px);
            }
        }
        let frame_b: Vec<u8> = frame_a
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0] ^ 0x5A, p[1] ^ 0x3C, p[2] ^ 0x69, 0xFF])
            .collect();

        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        let roundtrip_full = |buf: &[u8],
                              shadow: &mut ShadowBuffer,
                              srv: &mut ServerTileCache,
                              cli: &mut ClientTileCache,
                              comp: &mut ShardingCompressor,
                              decomp: &mut ShardingDecompressor,
                              canvas: &mut [u8]| {
            let ptr = buf.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, buf.len()) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                Some(shadow),
                Some(srv),
                comp,
                |s| streaming = Some(s),
            );
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut cur = std::io::Cursor::new(wire);
            let mut stream_opt = None;
            CompressedTileStream::read_from_stream(&mut cur, |s| {
                stream_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let val = ValidatedTileStream::new(stream_opt.unwrap()).unwrap();
            decompress_and_unfilter_streaming(val, decomp, canvas, Some(cli)).unwrap();
        };

        let roundtrip_inc = |buf: &[u8],
                             shadow: &mut ShadowBuffer,
                             srv: &mut ServerTileCache,
                             cli: &mut ClientTileCache,
                             comp: &mut ShardingCompressor,
                             decomp: &mut ShardingDecompressor,
                             canvas: &mut [u8]| {
            let ptr = buf.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, buf.len()) };
            let mut streaming = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                shadow,
                Some(srv),
                comp,
                |s| streaming = Some(s),
            );
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut cur = std::io::Cursor::new(wire);
            let mut stream_opt = None;
            CompressedTileStream::read_from_stream(&mut cur, |s| {
                stream_opt = Some(s);
                Ok(())
            })
            .unwrap();
            let val = ValidatedTileStream::new(stream_opt.unwrap()).unwrap();
            decompress_and_unfilter_streaming(val, decomp, canvas, Some(cli)).unwrap();
        };

        // Cold fills: A then B -> 8 L2 slots, 0 L1 slots.
        roundtrip_full(
            &frame_a,
            &mut shadow,
            &mut srv,
            &mut cli,
            compressor,
            decompressor,
            &mut canvas,
        );
        assert_eq!(canvas, frame_a);
        roundtrip_inc(
            &frame_b,
            &mut shadow,
            &mut srv,
            &mut cli,
            compressor,
            decompressor,
            &mut canvas,
        );
        assert_eq!(canvas, frame_b);
        assert_eq!(cli.occupied_slots(), 8);
        assert_eq!(cli.l1_occupied_slots(), 0);
        assert_eq!(srv.used_bytes(), cli.used_bytes());

        // 1st return to A: only the 1 AosZstd tile promotes to L1; the 3
        // Palette tiles (1/4/8-bpp) decode directly into `canvas`.
        roundtrip_inc(
            &frame_a,
            &mut shadow,
            &mut srv,
            &mut cli,
            compressor,
            decompressor,
            &mut canvas,
        );
        assert_eq!(canvas, frame_a);
        assert_eq!(cli.l1_occupied_slots(), 1);
        assert_eq!(cli.l1_used_bytes(), 256 * 256 * 4);
        assert_eq!(srv.used_bytes(), cli.used_bytes());

        // Return to B, then 2nd (steady) return to A: total 2 L1 slots
        // (1 AosZstd from A + 1 AosZstd from B), exact pixel parity & L2 lockstep.
        roundtrip_inc(
            &frame_b,
            &mut shadow,
            &mut srv,
            &mut cli,
            compressor,
            decompressor,
            &mut canvas,
        );
        assert_eq!(canvas, frame_b);
        assert_eq!(cli.l1_occupied_slots(), 2);
        assert_eq!(cli.l1_used_bytes(), 2 * 256 * 256 * 4);
        roundtrip_inc(
            &frame_a,
            &mut shadow,
            &mut srv,
            &mut cli,
            compressor,
            decompressor,
            &mut canvas,
        );
        assert_eq!(canvas, frame_a);
        assert_eq!(cli.l1_occupied_slots(), 2);
        assert_eq!(cli.l1_used_bytes(), 2 * 256 * 256 * 4);
        assert_eq!(srv.occupied_slots(), cli.occupied_slots());
        assert_eq!(srv.used_bytes(), cli.used_bytes());
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_s3fifo_l1_zero_l2_zero_and_220_frame_lockstep_stress() {
    with_test_codec(|compressor, decompressor| {
        let roundtrip = |streaming: StreamingCompressedTiles,
                         decomp: &mut ShardingDecompressor,
                         canvas: &mut [u8],
                         cli: &mut ClientTileCache|
         -> (RawBufferHeader, usize, usize) {
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let mut rdr = wire.as_slice();
            let mut rx_stream = None;
            CompressedTileStream::read_from_stream(&mut rdr, |s| {
                rx_stream = Some(s);
                Ok(())
            })
            .unwrap();
            assert!(rdr.is_empty());
            let stream = rx_stream.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let hits = tiles
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
                .count();
            let puts = tiles.iter().filter(|t| t.cache_put.is_some()).count();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in tiles {
                tx.send(Ok(t)).unwrap();
            }
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: header.clone(),
                tiles: rx,
            })
            .unwrap();
            if !validated.copy_rects().is_empty() {
                apply_copy_rects_in_place_parallel(
                    canvas,
                    header.metadata.stride as usize,
                    validated.copy_rects(),
                    decomp,
                );
            }
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            (header, hits, puts)
        };

        let assert_lockstep = |srv: &ServerTileCache, cli: &ClientTileCache, ctx: &str| {
            assert_eq!(srv.occupied_slots(), cli.occupied_slots(), "slots {ctx}");
            assert_eq!(srv.used_bytes(), cli.used_bytes(), "bytes {ctx}");
            assert_eq!(srv.small_slots(), cli.small_slots(), "small {ctx}");
            assert_eq!(srv.main_slots(), cli.main_slots(), "main {ctx}");
            assert_eq!(srv.l2_slot_states(), cli.l2_slot_states(), "per-slot {ctx}");
            assert!(
                srv.used_bytes() <= srv.config().l2_budget_bytes as usize,
                "budget exceeded {ctx}"
            );
        };

        // 1. `L2 = 0` (DISABLED): zero puts/hits, `reset_tile_cache = Some(DISABLED)`
        //    emitted once, and dormant shadow `quad_hashes` remain active.
        let w = 512usize;
        let h = 512usize;
        let stride = w * 4;
        let len = h * stride;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mut srv_dis = ServerTileCache::with_config(TileCacheConfig::DISABLED);
        srv_dis.mark_reset_pending();
        let mut cli_dis = ClientTileCache::with_budgets(0, TileCacheConfig::DISABLED);
        let mut shadow_dis = ShadowBuffer::new();
        let mut canvas_dis = vec![0xAAu8; len];
        let frame0 = make_textured_document(w, h, stride, BufferFormat::Xrgb8888);
        let mut frame1 = frame0.clone();
        for y in 0..128 {
            for x in 0..128 {
                let off = y * stride + x * 4;
                frame1[off] ^= 0x5A;
            }
        }

        let mut s0 = None;
        {
            let ptr = frame0.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow_dis),
                Some(&mut srv_dis),
                compressor,
                |s| s0 = Some(s),
            );
        }
        let (hdr0, hits0, puts0) =
            roundtrip(s0.unwrap(), decompressor, &mut canvas_dis, &mut cli_dis);
        assert_eq!(hdr0.reset_tile_cache, Some(TileCacheConfig::DISABLED));
        assert_eq!(hits0, 0);
        assert_eq!(puts0, 0);
        assert_canvas_matches_frame(&canvas_dis, &frame0, meta, 0);
        assert!(shadow_dis.compress_dormant(compressor));
        // Unchanged repaint on dormant shadow with disabled tile cache must NOT decompress!
        let mut s_unchanged = None;
        {
            let ptr = frame0.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let res = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow_dis,
                Some(&mut srv_dis),
                compressor,
                |s| s_unchanged = Some(s),
            );
            assert!(res.dirty_tiles.is_empty());
        }
        assert!(s_unchanged.is_none());
        assert!(
            shadow_dis.is_compressed(),
            "disabled tile cache must keep dormant shadow quad-hash prescreen working"
        );

        // Dirty incremental frame under disabled cache: zero puts/hits, reset=None.
        let mut s1 = None;
        {
            let ptr = frame1.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow_dis,
                Some(&mut srv_dis),
                compressor,
                |s| s1 = Some(s),
            );
        }
        let (hdr1, hits1, puts1) =
            roundtrip(s1.unwrap(), decompressor, &mut canvas_dis, &mut cli_dis);
        assert!(hdr1.reset_tile_cache.is_none());
        assert_eq!(hits1, 0);
        assert_eq!(puts1, 0);
        assert_eq!(srv_dis.occupied_slots(), 0);
        assert_eq!(cli_dis.occupied_slots(), 0);
        assert_canvas_matches_frame(&canvas_dis, &frame1, meta, 0);

        // 2. `L1 = 0` end-to-end with real Zstd Leaf + Hybrid Split tiles and
        //    `128x128` quadrant hits (direct decode via `quad_scratch_pixels` and
        //    direct sub-tile decode with zero L1 allocation).
        let hybrid_mode = CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        };
        let mut srv_l1z = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
        let mut cli_l1z = ClientTileCache::with_budgets(0, TileCacheConfig::DEFAULT);
        let mut sh_l1z = ShadowBuffer::new();
        let mut cv_l1z = vec![0u8; len];
        // Build a 512x512 frame where tile (0,0) has a photo quadrant + text quadrant
        // (triggers `TilePayload::Split` in Hybrid mode) and tile (256,0) is pure text (`Leaf`).
        let mut hybrid_a = make_textured_document(w, h, stride, BufferFormat::Xrgb8888);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for y in 0..128 {
            for x in 0..128 {
                let off = y * stride + x * 4;
                let r = next_u64();
                hybrid_a[off] = ((x * 2 + y) as u8).wrapping_add((r & 0x1F) as u8);
                hybrid_a[off + 1] = ((x + y * 2) as u8).wrapping_add(((r >> 8) & 0x1F) as u8);
                hybrid_a[off + 2] = ((x ^ y) as u8).wrapping_add(((r >> 16) & 0x1F) as u8);
                hybrid_a[off + 3] = 0xFF;
            }
        }
        let mut hybrid_b = hybrid_a.clone();
        for y in 0..128 {
            for x in 0..128 {
                let off = y * stride + x * 4;
                hybrid_b[off] = 0xEE;
                hybrid_b[off + 1] = 0x11;
                hybrid_b[off + 2] = 0x22;
            }
        }
        // Also alter one quadrant of the Leaf tile (256..384, 0..128) so returning
        // to `hybrid_a` exercises `128x128` quadrant hits on BOTH `Split` and `Leaf`!
        for y in 0..128 {
            for x in 256..384 {
                let off = y * stride + x * 4;
                hybrid_b[off] ^= 0x77;
            }
        }
        for (f_idx, frame) in [&hybrid_a, &hybrid_b, &hybrid_a].into_iter().enumerate() {
            let mut stream_opt = None;
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            if f_idx == 0 {
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(2),
                    meta,
                    hybrid_mode,
                    Some(&mut sh_l1z),
                    Some(&mut srv_l1z),
                    compressor,
                    |s| stream_opt = Some(s),
                );
            } else {
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(2),
                    meta,
                    hybrid_mode,
                    None,
                    &mut sh_l1z,
                    Some(&mut srv_l1z),
                    compressor,
                    |s| stream_opt = Some(s),
                );
            }
            let (_, hits, _) =
                roundtrip(stream_opt.unwrap(), decompressor, &mut cv_l1z, &mut cli_l1z);
            if f_idx == 2 {
                assert!(
                    hits >= 2,
                    "expected quadrant L2 hits on return to A, got {hits}"
                );
            }
            assert_eq!(cli_l1z.l1_occupied_slots(), 0);
            assert_eq!(cli_l1z.l1_used_bytes(), 0);
            assert_eq!(cli_l1z.l1_capacity_bytes(), 0);
            assert_lockstep(&srv_l1z, &cli_l1z, &format!("l1_zero frame {f_idx}"));
        }

        // 3. 220-frame randomized lockstep stress test under tight byte budget
        //    (`96 KiB` L2, `512 KiB` L1), mixing full/incremental, quadrant hits,
        //    deferred same-slot L1 promotions, intra-frame duplicates, lossless +
        //    hybrid lossy modes, and mid-stream resync/reconfigure.
        let tight_l2 = TileCacheConfig::new(96 * 1024, 512).unwrap();
        let l1_budget = 512 * 1024usize;
        let mut srv = ServerTileCache::with_config(tight_l2);
        let mut cli = ClientTileCache::with_budgets(l1_budget, tight_l2);
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        // Pre-build a pool of 24 distinct 256x256 tile patterns to compose frames.
        let mut tile_pool: Vec<Vec<u8>> = Vec::with_capacity(24);
        for t in 0..24usize {
            let mut tile = vec![0u8; 256 * 256 * 4];
            for y in 0..256 {
                for x in 0..256 {
                    let off = (y * 256 + x) * 4;
                    let r = next_u64();
                    if t % 4 == 0 {
                        // Structured UI/text pattern (Lossless leaf).
                        tile[off] = ((x / 8 + t * 13) & 0xFF) as u8;
                        tile[off + 1] = ((y / 8 + t * 7) & 0xFF) as u8;
                        tile[off + 2] = (((x / 16) ^ (y / 16) ^ t) * 19) as u8;
                    } else {
                        // High-entropy texture (exercises larger L2 compressed sizes & hybrid).
                        tile[off] = (r as u8).wrapping_add(t as u8);
                        tile[off + 1] = ((r >> 8) as u8).wrapping_add((x & 0xFF) as u8);
                        tile[off + 2] = ((r >> 16) as u8).wrapping_add((y & 0xFF) as u8);
                    }
                    tile[off + 3] = 0xFF;
                }
            }
            tile_pool.push(tile);
        }

        let compose_frame = |ids: [usize; 4], quad_patch: Option<(usize, usize)>| -> Vec<u8> {
            let mut buf = vec![0u8; len];
            let origins = [(0, 0), (256, 0), (0, 256), (256, 256)];
            for (slot, &(ox, oy)) in origins.iter().enumerate() {
                let src = &tile_pool[ids[slot]];
                for y in 0..256 {
                    let d_off = (oy + y) * stride + ox * 4;
                    let s_off = y * 256 * 4;
                    buf[d_off..d_off + 256 * 4].copy_from_slice(&src[s_off..s_off + 256 * 4]);
                }
            }
            if let Some((qx, qy)) = quad_patch {
                let alt = &tile_pool[23];
                for y in 0..128 {
                    let d_off = (qy * 128 + y) * stride + qx * 128 * 4;
                    let s_off = y * 256 * 4;
                    buf[d_off..d_off + 128 * 4].copy_from_slice(&alt[s_off..s_off + 128 * 4]);
                }
            }
            buf
        };

        let mut total_hits = 0usize;
        let mut total_puts = 0usize;
        let mut has_shadow = false;
        let mut prev_was_hybrid = false;
        for step in 0..220usize {
            if step == 110 {
                srv.reset_for_peer();
                has_shadow = false;
            } else if step == 165 {
                let smaller = TileCacheConfig::new(48 * 1024, 256).unwrap();
                srv.reconfigure(smaller);
                has_shadow = false;
            }

            let mode = if step % 7 == 0 {
                hybrid_mode
            } else {
                CompressionMode::Lossless
            };
            // Mix hot working set (0..4), duplicate tiles in same frame (exercises
            // intra-frame dedup & deferred same-slot hits), and scan churn (4..23).
            let ids = match step % 6 {
                0 => {
                    let hot = (step / 6) % 4;
                    [hot, hot, (hot + 1) % 4, (hot + 2) % 4]
                },
                1 => [0, 1, 2, 3],
                2 => {
                    let base = 4 + ((step * 3) % 19);
                    [base, (base + 1) % 23, (base + 2) % 23, (base + 3) % 23]
                },
                3 => {
                    let dup = (next_u64() as usize) % 6;
                    [dup, dup, dup, (dup + 1) % 6]
                },
                _ => [
                    (next_u64() as usize) % 23,
                    (next_u64() as usize) % 23,
                    (next_u64() as usize) % 23,
                    (next_u64() as usize) % 23,
                ],
            };
            let quad_patch = if step % 5 == 4 {
                Some((((next_u64() as usize) % 4), ((next_u64() as usize) % 4)))
            } else {
                None
            };
            let frame = compose_frame(ids, quad_patch);
            // Switching back from lossy Hybrid to Lossless requires a full
            // frame before asserting bit-exact lossless canvas parity, since
            // unchanged tiles would otherwise retain the prior lossy pixels.
            let do_full = !has_shadow
                || step % 9 == 0
                || (prev_was_hybrid && mode == CompressionMode::Lossless);
            prev_was_hybrid = mode != CompressionMode::Lossless;
            let mut stream_opt = None;
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            if do_full {
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(3),
                    meta,
                    mode,
                    Some(&mut shadow),
                    Some(&mut srv),
                    compressor,
                    |s| stream_opt = Some(s),
                );
                has_shadow = true;
            } else {
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(3),
                    meta,
                    mode,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    compressor,
                    |s| stream_opt = Some(s),
                );
            }

            if let Some(stream) = stream_opt {
                let (_, hits, puts) = roundtrip(stream, decompressor, &mut canvas, &mut cli);
                total_hits += hits;
                total_puts += puts;
                if mode == CompressionMode::Lossless {
                    assert_canvas_matches_frame(&canvas, &frame, meta, 0);
                }
            }
            assert_lockstep(&srv, &cli, &format!("stress step {step}"));
            assert!(cli.l1_used_bytes() <= l1_budget);
            assert!(cli.l1_capacity_bytes() <= l1_budget);
        }
        assert!(
            total_hits > 100,
            "expected heavy hit volume in stress test, got {total_hits}"
        );
        assert!(
            total_puts > 100,
            "expected heavy put volume in stress test, got {total_puts}"
        );
    });
}

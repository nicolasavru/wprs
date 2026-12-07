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
use std::sync::Mutex;

use super::assert_decodes_at_both_alignments;
use super::fill_smooth_photo;
use super::fill_ui_text;
use super::rect_psnr_rgb;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ClientTileCache;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::arch;
use crate::filtering::decompress_and_unfilter;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::encode::MIN_JPEG_DIM;
use crate::filtering::encode::encode_jpeg_leaf;
use crate::filtering::encode::filter_aos_zstd_leaf;
use crate::filtering::encode::filter_hybrid_tile;
use crate::filtering::encode::filter_lossless_leaf;
use crate::filtering::encode::tile_quadrants;
use crate::filtering::encode::try_encode_palette_leaf;
use crate::filtering::filter_and_compress;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::tile_cache::TileEncodeMeta;
use crate::filtering::tile_hash::RectScanMeta;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::CompressorWorkerState;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_quadtree_merge_split_and_quality() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let hybrid_444 = CompressionMode::hybrid_default();

        // 1. All-text `256x256` (both <= 256 palette AND > 256 ClearType with >= 35% bg)
        //    must NOT split and must decode bit-exact (`max_err == 0`).
        let meta_256 = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        for cleartype in [false, true] {
            let mut text_buf = vec![0u8; 256 * 256 * 4];
            fill_ui_text(&mut text_buf, 256, tr(0, 0, 256, 256), cleartype);
            let ptr = text_buf.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, text_buf.len()) };
            let tiles = filter_and_compress(bp, meta_256, hybrid_444, compressor);
            assert_eq!(tiles.tiles.len(), 1);
            if cleartype {
                assert_matches!(
                    tiles.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::AosZstd { .. })
                );
            } else {
                assert_matches!(
                    tiles.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::Palette { .. })
                );
            }
            assert_decodes_at_both_alignments(&tiles, &text_buf, decompressor);
        }

        // 2. All-photo `256x256` must merge into ONE `LeafPayload::Jpeg` across all
        //    subsampling modes, preserve high PSNR, and write byte 3 == `0xFF` on Xrgb8888.
        let mut photo_buf = vec![0u8; 256 * 256 * 4];
        fill_smooth_photo(&mut photo_buf, 256, tr(0, 0, 256, 256), 0x12);
        for (subsamp, min_psnr) in [
            (JpegSubsamp::Sub444, 38.0),
            (JpegSubsamp::Sub422, 36.0),
            (JpegSubsamp::Sub420, 34.0),
        ] {
            let mode = CompressionMode::Hybrid {
                quality: JpegQuality::DEFAULT,
                subsamp,
            };
            let ptr = photo_buf.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, photo_buf.len()) };
            let tiles = filter_and_compress(bp, meta_256, mode, compressor);
            assert_eq!(tiles.tiles.len(), 1);
            assert_matches!(
                tiles.tiles[0].payload,
                TilePayload::Leaf(LeafPayload::Jpeg {
                    alpha: AlphaChannel::Omitted,
                    ..
                })
            );
            let mut out = vec![0x33u8; photo_buf.len()];
            decompress_and_unfilter(&tiles, decompressor, &mut out).unwrap();
            assert!(
                out.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF),
                "Xrgb8888 JPEG decode must set byte 3 to 0xFF ({subsamp:?})"
            );
            let psnr = rect_psnr_rgb(&photo_buf, &out, 256, tr(0, 0, 256, 256));
            assert!(
                psnr >= min_psnr,
                "expected PSNR >= {min_psnr} dB for {subsamp:?}, got {psnr:.2}"
            );
        }

        // 3. Mixed `256x256` tile (TL palette UI text, TR ClearType text, BL & BR photos)
        //    must emit `TilePayload::Split` of 4 quadrants where text quadrants decode
        //    BIT-EXACT and photo quadrants decode as JPEG with high PSNR through wire framing.
        let mut mixed = vec![0u8; 256 * 256 * 4];
        let q_tl = tr(0, 0, 128, 128);
        let q_tr = tr(128, 0, 128, 128);
        let q_bl = tr(0, 128, 128, 128);
        let q_br = tr(128, 128, 128, 128);
        fill_ui_text(&mut mixed, 256, q_tl, false);
        fill_ui_text(&mut mixed, 256, q_tr, true);
        fill_smooth_photo(&mut mixed, 256, q_bl, 0xFF);
        fill_smooth_photo(&mut mixed, 256, q_br, 0xFF);

        let ptr = mixed.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, mixed.len()) };
        let mut streaming_opt = None;
        filter_and_compress_full_streaming(
            bp,
            ClientId(1),
            WlSurfaceId(2),
            meta_256,
            hybrid_444,
            None,
            None,
            compressor,
            |s| streaming_opt = Some(s),
        );
        let mut wire = Vec::new();
        streaming_opt.unwrap().framed_write(&mut wire).unwrap();

        let mut rx_stream = None;
        let mut rdr = wire.as_slice();
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            rx_stream = Some(s);
            Ok(())
        })
        .unwrap();
        assert!(rdr.is_empty());
        let stream = rx_stream.unwrap();
        let wire_tiles: Vec<CompressedTile> = stream
            .tiles
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(wire_tiles.len(), 1);
        let TilePayload::Split(subs) = &wire_tiles[0].payload else {
            panic!("expected TilePayload::Split for mixed 256x256 tile");
        };
        assert_eq!(subs.len(), 4);
        assert_matches!(subs[0].payload, LeafPayload::Palette { .. });
        assert_matches!(subs[1].payload, LeafPayload::AosZstd { .. });
        assert_matches!(subs[2].payload, LeafPayload::Jpeg { .. });
        assert_matches!(subs[3].payload, LeafPayload::Jpeg { .. });

        let mut mixed_out = vec![0x55u8; mixed.len()];
        decompress_and_unfilter(
            &CompressedTiles {
                metadata: meta_256,
                tile_rects: stream.header.tile_rects,
                tiles: wire_tiles,
            },
            decompressor,
            &mut mixed_out,
        )
        .unwrap();
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_tl).is_infinite());
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_tr).is_infinite());
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_bl) >= 38.0);
        assert!(rect_psnr_rgb(&mixed, &mixed_out, 256, q_br) >= 38.0);

        // 4. Non-splittable `<= 128x128` photo encodes as a single JPEG leaf;
        //    thin/small `< 16`px photos stay lossless bit-exact.
        for (w, h, expect_jpeg) in [(100i32, 80i32, true), (256, 12, false), (12, 256, false)] {
            let meta = BufferMetadata {
                width: w,
                height: h,
                stride: w * 4,
                format: BufferFormat::Xrgb8888,
            };
            let mut buf = vec![0u8; (w * h * 4) as usize];
            fill_smooth_photo(&mut buf, w as usize, tr(0, 0, w as u32, h as u32), 0xFF);
            let ptr = buf.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, buf.len()) };
            let tiles = filter_and_compress(bp, meta, hybrid_444, compressor);
            assert_eq!(tiles.tiles.len(), 1);
            assert_eq!(
                matches!(
                    tiles.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::Jpeg { .. })
                ),
                expect_jpeg
            );
            if !expect_jpeg {
                assert_decodes_at_both_alignments(&tiles, &buf, decompressor);
            }
        }

        // 5. Mixed edge tile (`256x132`): top-left text, top-right photo, bottom
        //    `128x4` slivers (`h < MIN_JPEG_DIM`) must stay lossless inside `Split`.
        let meta_edge = BufferMetadata {
            width: 256,
            height: 132,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mut edge_buf = vec![0u8; 256 * 132 * 4];
        fill_ui_text(&mut edge_buf, 256, tr(0, 0, 128, 128), false);
        fill_smooth_photo(&mut edge_buf, 256, tr(128, 0, 128, 128), 0xFF);
        fill_smooth_photo(&mut edge_buf, 256, tr(0, 128, 256, 4), 0xFF);
        let ptr = edge_buf.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, edge_buf.len()) };
        let edge_tiles = filter_and_compress(bp, meta_edge, hybrid_444, compressor);
        let TilePayload::Split(edge_subs) = &edge_tiles.tiles[0].payload else {
            panic!("expected Split for mixed 256x132 tile");
        };
        assert_eq!(edge_subs.len(), 4);
        assert_matches!(edge_subs[0].payload, LeafPayload::Palette { .. });
        assert_matches!(edge_subs[1].payload, LeafPayload::Jpeg { .. });
        assert!(!matches!(edge_subs[2].payload, LeafPayload::Jpeg { .. }));
        assert!(!matches!(edge_subs[3].payload, LeafPayload::Jpeg { .. }));
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_argb_translucent_jpeg_bit_exact_alpha() {
    with_test_codec(|compressor, decompressor| {
        let meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        };
        let mode = CompressionMode::hybrid_default();

        // Constant translucent alpha (`0x77`).
        let mut const_a = vec![0u8; 256 * 256 * 4];
        fill_smooth_photo(
            &mut const_a,
            256,
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            0x77,
        );
        let ptr = const_a.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, const_a.len()) };
        let tiles = filter_and_compress(bp, meta, mode, compressor);
        assert_matches!(
            tiles.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::Jpeg {
                alpha: AlphaChannel::Constant(0x77),
                ..
            })
        );
        let mut out = vec![0u8; const_a.len()];
        decompress_and_unfilter(&tiles, decompressor, &mut out).unwrap();
        assert!(out.as_chunks::<4>().0.iter().all(|px| px[3] == 0x77));
        assert!(
            rect_psnr_rgb(
                &const_a,
                &out,
                256,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 256,
                    h: 256
                }
            ) >= 38.0
        );

        // Varying alpha gradient on photo -> bit-exact alpha channel on every pixel.
        let mut var_a = const_a;
        for y in 0..256usize {
            for x in 0..256usize {
                var_a[(y * 256 + x) * 4 + 3] = ((x + y * 3) & 0xFF) as u8;
            }
        }
        let ptr = var_a.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, var_a.len()) };
        let tiles = filter_and_compress(bp, meta, mode, compressor);
        assert_matches!(
            tiles.tiles[0].payload,
            TilePayload::Leaf(LeafPayload::Jpeg {
                alpha: AlphaChannel::Uncompressed(_) | AlphaChannel::Zstd(_),
                ..
            })
        );
        out.fill(0);
        decompress_and_unfilter(&tiles, decompressor, &mut out).unwrap();
        for (i, (got, exp)) in out
            .as_chunks::<4>()
            .0
            .iter()
            .zip(var_a.as_chunks::<4>().0.iter())
            .enumerate()
        {
            assert_eq!(got[3], exp[3], "alpha mismatch at pixel {i}");
        }
        assert!(
            rect_psnr_rgb(
                &var_a,
                &out,
                256,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 256,
                    h: 256
                }
            ) >= 38.0
        );
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_incremental_skip_zero_generation_loss() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let mode = CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        };
        let mut frame = vec![0u8; 256 * 256 * 4];
        fill_smooth_photo(&mut frame, 256, tr(0, 0, 256, 256), 0xFF);
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; frame.len()];

        // Initial full sync encodes JPEG and snapshots raw `wl_shm` into `shadow`.
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                mode,
                Some(&mut shadow),
                None,
                compressor,
                |s| streaming = Some(s),
            );
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }
        let canvas_after_f1 = canvas.clone();

        // Unchanged frame emits 0 tiles -> zero generation loss.
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                mode,
                None,
                &mut shadow,
                None,
                compressor,
                |_| panic!("unchanged hybrid frame must emit 0 tiles"),
            );
            assert!(diff.is_unchanged());
        }

        // Edit only top-left `128x128` quadrant -> only TL transmitted; untouched
        // quadrants keep exact Frame-1 decoded bytes with zero generation loss.
        fill_ui_text(&mut frame, 256, tr(0, 0, 128, 128), false);
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            let mut streaming = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                mode,
                None,
                &mut shadow,
                None,
                compressor,
                |s| streaming = Some(s),
            );
            assert!(diff.copy_rects.is_empty());
            assert_eq!(diff.dirty_tiles, vec![tr(0, 0, 128, 128)]);
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }
        // TL text quadrant is bit-exact; untouched quadrants are byte-identical to Frame 1.
        assert!(rect_psnr_rgb(&frame, &canvas, 256, tr(0, 0, 128, 128)).is_infinite());
        for y in 0..256usize {
            for x in 0..256usize {
                if x >= 128 || y >= 128 {
                    let off = (y * 256 + x) * 4;
                    assert_eq!(&canvas[off..off + 4], &canvas_after_f1[off..off + 4]);
                }
            }
        }
    });
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_filter_hybrid_tile_single_pass_bit_exact_parity() {
    // Exact oracle for RGB `is_text_safe` matching the reference two-pass
    // hybrid classifier (`<= 256` unique RGB colors, `>= 35%` dominant RGB,
    // or bimodal smooth-gradient + multi-stroke sharp edges).
    fn ref_is_text_safe(frame: &[u8], stride_px: usize, rect: TileRect) -> bool {
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = tw * th;
        for ry in 0..th {
            for rx in 0..tw {
                let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let rgb = u32::from_le_bytes([frame[off], frame[off + 1], frame[off + 2], 0xFF]);
                *counts.entry(rgb).or_insert(0) += 1;
            }
        }
        if counts.len() <= 256 {
            return true;
        }
        if counts.values().copied().max().unwrap_or(0) * 100 >= n_px * 35 {
            return true;
        }
        if tw < 2 || th < 6 {
            return false;
        }
        let n_pairs = th * (tw - 1);
        let mut smooth = 0usize;
        let mut sharp = 0usize;
        let mut text_rows = 0usize;
        for ry in 0..th {
            let mut prev_sharp = false;
            let mut runs = 0usize;
            for rx in 1..tw {
                let o1 = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let o0 = o1 - 4;
                let d = frame[o1]
                    .abs_diff(frame[o0])
                    .max(frame[o1 + 1].abs_diff(frame[o0 + 1]))
                    .max(frame[o1 + 2].abs_diff(frame[o0 + 2]));
                if d <= 3 {
                    smooth += 1;
                    prev_sharp = false;
                } else if d >= 40 {
                    sharp += 1;
                    if !prev_sharp {
                        runs += 1;
                    }
                    prev_sharp = true;
                } else {
                    prev_sharp = false;
                }
            }
            if runs >= 6 {
                text_rows += 1;
            }
        }
        let mid = n_pairs - smooth - sharp;
        smooth * 100 >= n_pairs * 60
            && sharp * 100 >= n_pairs
            && mid * 100 <= n_pairs * 12
            && text_rows >= 6
    }

    fn ref_filter_hybrid_tile<const HAS_ALPHA: bool>(
        tier: arch::Tier,
        frame: &[u8],
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
        quality: JpegQuality,
        subsamp: JpegSubsamp,
        meta: &TileEncodeMeta,
        state: &mut CompressorWorkerState,
    ) -> TilePayload {
        if let Some(px) = meta.tile.solid_px {
            return TilePayload::Leaf(LeafPayload::Solid(px));
        }
        let tw = rect.w as usize;
        let th = rect.h as usize;
        if tw < MIN_JPEG_DIM || th < MIN_JPEG_DIM {
            return TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
                tier, aos, stride_px, rect, meta.tile, state,
            ));
        }
        if let Some(leaf) = try_encode_palette_leaf::<HAS_ALPHA>(
            tier,
            aos,
            stride_px,
            rect,
            meta.tile.all_opaque,
            state,
        ) {
            return TilePayload::Leaf(leaf);
        }
        if tw <= SUBTILE_W && th <= SUBTILE_H {
            return TilePayload::Leaf(if ref_is_text_safe(frame, stride_px, rect) {
                if HAS_ALPHA && !meta.tile.all_opaque {
                    filter_aos_zstd_leaf::<true>(tier, aos, stride_px, rect, state)
                } else {
                    filter_aos_zstd_leaf::<false>(tier, aos, stride_px, rect, state)
                }
            } else if HAS_ALPHA && !meta.tile.all_opaque {
                encode_jpeg_leaf::<true>(
                    tier, aos, false, stride_px, rect, quality, subsamp, false, state,
                )
            } else {
                encode_jpeg_leaf::<false>(
                    tier, aos, false, stride_px, rect, quality, subsamp, false, state,
                )
            });
        }
        let (quads, n_quads) = tile_quadrants(rect);
        let mut safe = [false; 4];
        let mut text_safe_count = 0usize;
        for q in 0..n_quads {
            safe[q] =
                meta.quads[q].solid_px.is_some() || ref_is_text_safe(frame, stride_px, quads[q]);
            text_safe_count += usize::from(safe[q]);
        }
        if text_safe_count == n_quads {
            TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
                filter_aos_zstd_leaf::<true>(tier, aos, stride_px, rect, state)
            } else {
                filter_aos_zstd_leaf::<false>(tier, aos, stride_px, rect, state)
            })
        } else if text_safe_count == 0 {
            TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
                encode_jpeg_leaf::<true>(
                    tier, aos, false, stride_px, rect, quality, subsamp, false, state,
                )
            } else {
                encode_jpeg_leaf::<false>(
                    tier, aos, false, stride_px, rect, quality, subsamp, false, state,
                )
            })
        } else {
            let mut sub_tiles = Vec::with_capacity(n_quads);
            for q in 0..n_quads {
                let qrect = quads[q];
                let qmeta = meta.quads[q];
                let payload = if let Some(px) = qmeta.solid_px {
                    LeafPayload::Solid(px)
                } else if safe[q] {
                    filter_lossless_leaf::<HAS_ALPHA>(tier, aos, stride_px, qrect, qmeta, state)
                } else if (qrect.w as usize) < MIN_JPEG_DIM || (qrect.h as usize) < MIN_JPEG_DIM {
                    if HAS_ALPHA && !qmeta.all_opaque {
                        filter_aos_zstd_leaf::<true>(tier, aos, stride_px, qrect, state)
                    } else {
                        filter_aos_zstd_leaf::<false>(tier, aos, stride_px, qrect, state)
                    }
                } else if HAS_ALPHA && !qmeta.all_opaque {
                    encode_jpeg_leaf::<true>(
                        tier, aos, false, stride_px, qrect, quality, subsamp, false, state,
                    )
                } else {
                    encode_jpeg_leaf::<false>(
                        tier, aos, false, stride_px, qrect, quality, subsamp, false, state,
                    )
                };
                sub_tiles.push(SubTile {
                    rect: qrect,
                    payload,
                });
            }
            TilePayload::Split(sub_tiles)
        }
    }

    fn scan_meta<const HAS_ALPHA: bool>(
        frame: &[u8],
        stride_px: usize,
        rect: TileRect,
    ) -> RectScanMeta {
        let mut first = None;
        let mut solid = true;
        let mut all_opaque = true;
        for ry in 0..rect.h as usize {
            for rx in 0..rect.w as usize {
                let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
                let mut px = [frame[off], frame[off + 1], frame[off + 2], frame[off + 3]];
                if !HAS_ALPHA {
                    px[3] = 0xFF;
                } else if px[3] != 0xFF {
                    all_opaque = false;
                }
                match first {
                    None => first = Some(px),
                    Some(f) if f != px => solid = false,
                    _ => {},
                }
            }
        }
        RectScanMeta {
            solid_px: if solid { first } else { None },
            all_opaque,
        }
    }

    fn build_tile_meta<const HAS_ALPHA: bool>(
        frame: &[u8],
        stride_px: usize,
        rect: TileRect,
    ) -> TileEncodeMeta {
        let tile = scan_meta::<HAS_ALPHA>(frame, stride_px, rect);
        let mut quads = [RectScanMeta::UNKNOWN; 4];
        if rect.w as usize > SUBTILE_W || rect.h as usize > SUBTILE_H {
            let (qs, nq) = tile_quadrants(rect);
            for q in 0..nq {
                quads[q] = scan_meta::<HAS_ALPHA>(frame, stride_px, qs[q]);
            }
        }
        TileEncodeMeta { tile, quads }
    }

    fn fill_solid(buf: &mut [u8], stride: usize, r: TileRect, px: [u8; 4]) {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                buf[off..off + 4].copy_from_slice(&px);
            }
        }
    }

    fn fill_n_colors(
        buf: &mut [u8],
        stride: usize,
        r: TileRect,
        n_colors: usize,
        salt: usize,
        alpha_fn: impl Fn(usize) -> u8,
    ) {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let i = ry * r.w as usize + rx;
                let c = (i % n_colors) + salt;
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                buf[off] = (c & 0xFF) as u8;
                buf[off + 1] = ((c >> 8) & 0xFF) as u8;
                buf[off + 2] = ((c * 37) & 0xFF) as u8;
                buf[off + 3] = alpha_fn(i);
            }
        }
    }

    fn fill_dominant_bg(
        buf: &mut [u8],
        stride: usize,
        r: TileRect,
        dom_count: usize,
        late: bool,
        alpha_fn: impl Fn(usize) -> u8,
    ) {
        let n = r.w as usize * r.h as usize;
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let i = ry * r.w as usize + rx;
                let is_dom = if late {
                    i >= n - dom_count
                } else {
                    i < dom_count
                };
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                if is_dom {
                    buf[off] = 240;
                    buf[off + 1] = 242;
                    buf[off + 2] = 245;
                } else {
                    let u = i + 500;
                    buf[off] = (u & 0xFF) as u8;
                    buf[off + 1] = ((u >> 8) & 0xFF) as u8;
                    buf[off + 2] = ((u.wrapping_mul(13)) & 0xFF) as u8;
                }
                buf[off + 3] = alpha_fn(i);
            }
        }
    }

    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let tier = arch::Tier::detect();
    let stride = 300usize;
    let canvas_h = 280usize;
    let mut comp_got = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp_ref = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();

    let mut check_case = |label: &str, buf: &[u8], rect: TileRect| {
        let ptr = buf.as_ptr().cast::<Vec4u8>();
        let aos = unsafe { BufferPointer::new(&ptr, buf.len() / 4) };
        let meta_xrgb = build_tile_meta::<false>(buf, stride, rect);
        let meta_argb = build_tile_meta::<true>(buf, stride, rect);

        for (m_tag, m_x, m_a) in [
            ("known", meta_xrgb, meta_argb),
            ("unknown", TileEncodeMeta::UNKNOWN, TileEncodeMeta::UNKNOWN),
        ] {
            let q85 = JpegQuality::new(85).unwrap();
            let got_pair = Mutex::new(None);
            comp_got.pool.execute(1, |st_got| {
                let gx = filter_hybrid_tile::<false>(
                    tier,
                    aos,
                    true,
                    stride,
                    rect,
                    q85,
                    JpegSubsamp::Sub420,
                    false,
                    &m_x,
                    st_got,
                );
                let ga = filter_hybrid_tile::<true>(
                    tier,
                    aos,
                    true,
                    stride,
                    rect,
                    q85,
                    JpegSubsamp::Sub420,
                    false,
                    &m_a,
                    st_got,
                );
                *got_pair.lock().unwrap() = Some((gx, ga));
            });
            let ref_pair = Mutex::new(None);
            comp_ref.pool.execute(1, |st_ref| {
                let rx = ref_filter_hybrid_tile::<false>(
                    tier,
                    buf,
                    aos,
                    stride,
                    rect,
                    q85,
                    JpegSubsamp::Sub420,
                    &m_x,
                    st_ref,
                );
                let ra = ref_filter_hybrid_tile::<true>(
                    tier,
                    buf,
                    aos,
                    stride,
                    rect,
                    q85,
                    JpegSubsamp::Sub420,
                    &m_a,
                    st_ref,
                );
                *ref_pair.lock().unwrap() = Some((rx, ra));
            });
            let (got_x, got_a) = got_pair.into_inner().unwrap().unwrap();
            let (ref_x, ref_a) = ref_pair.into_inner().unwrap().unwrap();
            assert_eq!(got_x, ref_x, "Xrgb8888 mismatch on {label} ({m_tag})");
            assert_eq!(got_a, ref_a, "Argb8888 mismatch on {label} ({m_tag})");
        }
    };

    // 1. Non-splittable leaves (`<= 128x128`): Solid, 2/16/256 palette, 257 boundary,
    //    DominantBg (below & above 35%, early & late, translucent RGB dominant), Photo, thin strip.
    for rect in [
        tr(8, 6, 128, 128),
        tr(4, 4, 73, 51),
        tr(0, 0, 16, 16),
        tr(0, 0, 128, 8),
    ] {
        let n = rect.w as usize * rect.h as usize;
        let thresh = (n * 35).div_ceil(100);
        let mut buf = vec![0xAAu8; stride * canvas_h * 4];

        fill_solid(&mut buf, stride, rect, [10, 20, 30, 0xFF]);
        check_case("leaf_solid", &buf, rect);

        for n_col in [2usize, 16, 256] {
            fill_n_colors(&mut buf, stride, rect, n_col, 0, |i| {
                0x80 + ((i * 7) & 0x7F) as u8
            });
            check_case("leaf_palette_var_alpha", &buf, rect);
            fill_n_colors(&mut buf, stride, rect, n_col, 0, |_| 0xFF);
            check_case("leaf_palette_opaque", &buf, rect);
        }

        if n >= 257 {
            fill_n_colors(&mut buf, stride, rect, 257, 0, |_| 0xFF);
            check_case("leaf_257_photo", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh - 1, false, |_| 0xFF);
            check_case("leaf_dom_below_early", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh, false, |_| 0xFF);
            check_case("leaf_dom_at_early", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh, true, |_| 0xFF);
            check_case("leaf_dom_at_late", &buf, rect);

            fill_dominant_bg(&mut buf, stride, rect, thresh, true, |i| {
                0x80 + (i & 0x3F) as u8
            });
            check_case("leaf_dom_at_late_translucent", &buf, rect);
        }
    }

    // 2. Splittable `256x256` tiles:
    //    (a) Whole-tile palette, (b) All-Photo, (c) All-TextSafe (>256 global,
    //        both `ovf_ry < 128` and `ovf_ry >= 128`!), (d) Mixed Split with
    //        Solid + Palette + DominantBg + Photo in both `ovf_ry < 128` and
    //        `ovf_ry >= 128` layouts!
    let r256 = tr(12, 8, 256, 256);
    let q0 = tr(12, 8, 128, 128);
    let q1 = tr(140, 8, 128, 128);
    let q2 = tr(12, 136, 128, 128);
    let q3 = tr(140, 136, 128, 128);
    let mut buf = vec![0x55u8; stride * canvas_h * 4];

    // (a) Whole-tile <= 256 palette
    fill_n_colors(&mut buf, stride, r256, 200, 0, |_| 0xFF);
    check_case("split_whole_palette", &buf, r256);

    // (b) All-Photo
    fill_n_colors(&mut buf, stride, r256, 10_000, 0, |_| 0xFF);
    check_case("split_all_photo", &buf, r256);

    // (c1) All-TextSafe with `ovf_ry >= 128` (Q0+Q1 <= 200 colors total, Q2+Q3 add 200 more)
    fill_n_colors(&mut buf, stride, q0, 100, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q1, 100, 100, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 100, 200, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q3, 100, 300, |_| 0xFF);
    check_case("split_all_textsafe_ovf_ge_128", &buf, r256);

    // (c2) All-TextSafe with `ovf_ry < 128` (Q0+Q1 > 256 colors, each quad DominantBg)
    let q_thresh = (128 * 128 * 35usize).div_ceil(100);
    fill_dominant_bg(&mut buf, stride, q0, q_thresh + 200, false, |_| 0xFF);
    fill_dominant_bg(&mut buf, stride, q1, q_thresh + 200, true, |_| 0xFF);
    fill_dominant_bg(&mut buf, stride, q2, q_thresh + 200, false, |i| {
        0x90 + (i & 0x1F) as u8
    });
    fill_n_colors(&mut buf, stride, q3, 12, 0, |_| 0xFF);
    check_case("split_all_textsafe_ovf_lt_128_mixed_alpha", &buf, r256);

    // (d1) Mixed Split with `ovf_ry < 128`: Q0 Solid, Q1 Photo, Q2 Palette, Q3 DominantBg
    fill_solid(&mut buf, stride, q0, [11, 22, 33, 0xFF]);
    fill_n_colors(&mut buf, stride, q1, 8000, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 64, 0, |i| 0xC0 + (i & 3) as u8);
    fill_dominant_bg(&mut buf, stride, q3, q_thresh, true, |_| 0xFF);
    check_case("split_mixed_ovf_lt_128", &buf, r256);

    // (d2) Mixed Split with `ovf_ry >= 128`: Q0+Q1 <= 200 colors total (deferred!), Q2 Palette, Q3 Photo
    fill_n_colors(&mut buf, stride, q0, 80, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q1, 80, 80, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 120, 400, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q3, 8000, 1000, |_| 0xFF);
    check_case("split_mixed_ovf_ge_128", &buf, r256);

    // (d3) Translucent mixed split where Q0 has <= 256 RGB colors but > 256 BGRA colors
    fill_n_colors(&mut buf, stride, q0, 32, 0, |i| 0x80 + (i & 0x3F) as u8);
    fill_n_colors(&mut buf, stride, q1, 16, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, q2, 8000, 0, |i| 0xA0 + (i & 0x1F) as u8);
    fill_solid(&mut buf, stride, q3, [44, 55, 66, 0x80]);
    check_case("split_mixed_translucent_rgb_vs_bgra", &buf, r256);

    // 3. Splittable 2-quadrant edge tiles:
    //    - Vertical `100x200` with `ovf_ry >= 128` (top palette, bottom photo)
    let rv = tr(10, 10, 100, 200);
    fill_n_colors(&mut buf, stride, tr(10, 10, 100, 128), 32, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, tr(10, 138, 100, 72), 4000, 0, |_| 0xFF);
    check_case("edge_vertical_2quad_ovf_ge_128", &buf, rv);

    //    - Horizontal `200x100` (left palette, right photo)
    let rh = tr(10, 10, 200, 100);
    fill_n_colors(&mut buf, stride, tr(10, 10, 128, 100), 16, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, tr(138, 10, 72, 100), 4000, 0, |_| 0xFF);
    check_case("edge_horizontal_2quad", &buf, rh);

    //    - Bottom-strip `< MIN_JPEG_DIM` (`256x136`: top palette, bottom `128x8` photo)
    let re = tr(0, 0, 256, 136);
    fill_n_colors(&mut buf, stride, tr(0, 0, 256, 128), 20, 0, |_| 0xFF);
    fill_n_colors(&mut buf, stride, tr(0, 128, 256, 8), 2000, 0, |_| 0xFF);
    check_case("edge_256x136_thin_bottom_photo", &buf, re);

    // 4. Bimodal gradient-backed text (`> 256` unique RGB, `< 35%` dominant):
    //    both standalone `128x128` leaf and mixed `256x256` Split (1 bimodal
    //    gradient-text quadrant + 3 natural photo quadrants).
    let fill_bimodal_grad_text = |buf: &mut [u8], r: TileRect, alpha_fn: fn(usize) -> u8| {
        for ry in 0..r.h as usize {
            for rx in 0..r.w as usize {
                let off = ((r.y as usize + ry) * stride + r.x as usize + rx) * 4;
                let is_stroke = (20..60).contains(&ry) && (rx % 9) < 2 && (8..116).contains(&rx);
                if is_stroke {
                    buf[off] = 250;
                    buf[off + 1] = 250;
                    buf[off + 2] = 252;
                } else {
                    // Smooth 2D diagonal gradient (`> 256` unique RGB, step `<= 2`).
                    buf[off] = (60 + rx) as u8;
                    buf[off + 1] = (40 + ry) as u8;
                    buf[off + 2] = (140 + ((rx + ry) / 2)) as u8;
                }
                buf[off + 3] = alpha_fn(ry * r.w as usize + rx);
            }
        }
    };
    fill_bimodal_grad_text(&mut buf, q0, |_| 0xFF);
    check_case("leaf_bimodal_grad_text_opaque", &buf, q0);
    fill_bimodal_grad_text(&mut buf, q0, |i| 0x80 + (i & 0x7F) as u8);
    check_case("leaf_bimodal_grad_text_translucent", &buf, q0);

    fill_n_colors(&mut buf, stride, r256, 12_000, 0, |_| 0xFF);
    fill_bimodal_grad_text(&mut buf, q1, |_| 0xFF);
    check_case("split_mixed_bimodal_quad_plus_3_photo", &buf, r256);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_bimodal_protects_gradient_text_and_keeps_photos_jpeg() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let hybrid = CompressionMode::Hybrid {
        quality: JpegQuality::DEFAULT,
        subsamp: JpegSubsamp::Sub444,
    };
    let encode_and_check = |label: &str,
                            frame: &[u8],
                            w: usize,
                            h: usize,
                            expect_lossless: bool,
                            comp: &mut ShardingCompressor,
                            decomp: &mut ShardingDecompressor| {
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: (w * 4) as i32,
            format: BufferFormat::Xrgb8888,
        };
        let ptr = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
        let ct = filter_and_compress(bp, meta, hybrid, comp);
        assert_eq!(ct.tiles.len(), 1, "{label}: expected 1 tile");
        let mut decoded = vec![0u8; frame.len()];
        decompress_and_unfilter(&ct, decomp, &mut decoded).unwrap();
        if expect_lossless {
            assert!(
                matches!(
                    ct.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::AosZstd { .. })
                ),
                "{label}: expected bimodal TextSafe AosZstd, got {:?}",
                ct.tiles[0].payload
            );
            assert_eq!(decoded, frame, "{label}: lossless decode must be bit-exact");
        } else {
            assert!(
                matches!(
                    ct.tiles[0].payload,
                    TilePayload::Leaf(LeafPayload::Jpeg { .. })
                ),
                "{label}: expected Photo Jpeg, got {:?}",
                ct.tiles[0].payload
            );
        }
    };

    let (w, h) = (128usize, 128usize);

    // 1. Positive: crisp white glyph strokes over smooth 2D gradient (>256 colors, <2% dom).
    let mut grad_text = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let stroke = (16..40).contains(&y) && (x % 8) < 2 && (10..110).contains(&x);
            if stroke {
                grad_text[off..off + 4].copy_from_slice(&[255, 255, 255, 0xFF]);
            } else {
                grad_text[off] = (180 - x / 2) as u8;
                grad_text[off + 1] = (55 + y / 2) as u8;
                grad_text[off + 2] = (90 + (x + y) / 2) as u8;
                grad_text[off + 3] = 0xFF;
            }
        }
    }
    encode_and_check("grad_text", &grad_text, w, h, true, &mut comp, &mut decomp);

    // 2. Positive: multi-band syntax diff (5 bands <25% each + AA strokes, >256 colors).
    let bands: [[u8; 3]; 5] = [
        [255, 242, 232],
        [230, 228, 255],
        [228, 248, 224],
        [250, 248, 246],
        [212, 242, 255],
    ];
    let mut multiband = vec![0u8; w * h * 4];
    for y in 0..h {
        let band = bands[(y * 5) / h];
        for x in 0..w {
            let off = (y * w + x) * 4;
            let phase = x % 7;
            // Add slight horizontal tint across gutter/body so unique RGB > 256.
            let bg = [
                band[0].saturating_sub((x / 16) as u8),
                band[1].saturating_sub((y % 8) as u8),
                band[2],
            ];
            let px = if (y % 16) < 10 && phase < 2 && (8..120).contains(&x) {
                [35, 30, 160]
            } else if (y % 16) < 10 && phase == 2 && (8..120).contains(&x) {
                // 1-px AA blend
                [(bg[0] / 2) + 17, (bg[1] / 2) + 15, (bg[2] / 2) + 80]
            } else {
                bg
            };
            multiband[off..off + 4].copy_from_slice(&[px[0], px[1], px[2], 0xFF]);
        }
    }
    encode_and_check(
        "multiband_diff",
        &multiband,
        w,
        h,
        true,
        &mut comp,
        &mut decomp,
    );

    // 3. Negative: pure smooth 2D gradient (>256 colors, 0 sharp edges) -> Jpeg.
    let mut pure_grad = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            pure_grad[off] = (40 + x) as u8;
            pure_grad[off + 1] = (60 + y) as u8;
            pure_grad[off + 2] = (80 + (x + y) / 2) as u8;
            pure_grad[off + 3] = 0xFF;
        }
    }
    encode_and_check("pure_grad", &pure_grad, w, h, false, &mut comp, &mut decomp);

    // 4. Negative: bokeh + single glossy diagonal specular ribbon (2 runs/row) -> Jpeg.
    let mut ribbon = pure_grad.clone();
    for y in 0..h {
        let cx = 24 + y / 2;
        for x in cx.saturating_sub(2)..=(cx + 2).min(w - 1) {
            let off = (y * w + x) * 4;
            ribbon[off..off + 4].copy_from_slice(&[252, 252, 252, 0xFF]);
        }
    }
    encode_and_check(
        "glossy_ribbon_2runs",
        &ribbon,
        w,
        h,
        false,
        &mut comp,
        &mut decomp,
    );

    // 5. Negative: broadband natural-like texture (`mid` steps 8..30) -> Jpeg.
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut photo = vec![0u8; w * h * 4];
    let mut cur = [120u8; 3];
    for y in 0..h {
        for x in 0..w {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            for (c, ch) in cur.iter_mut().enumerate() {
                let delta = ((rng >> (40 + c * 6)) & 31) as i16 - 16;
                *ch = (i16::from(*ch) + delta).clamp(10, 245) as u8;
            }
            let off = (y * w + x) * 4;
            photo[off..off + 4].copy_from_slice(&[cur[0], cur[1], cur[2], 0xFF]);
        }
    }
    encode_and_check(
        "broadband_photo",
        &photo,
        w,
        h,
        false,
        &mut comp,
        &mut decomp,
    );
}
/// Generates a deterministic high-entropy photographic frame guaranteed to
/// exceed `TextSafe` thresholds on every tile (forcing `LeafPayload::Jpeg`).
fn make_photo_bgra(
    w: usize,
    h: usize,
    stride: usize,
    alpha_fn: impl Fn(usize, usize) -> u8,
) -> Vec<u8> {
    let mut buf = vec![0xA5u8; h * stride];
    for y in 0..h {
        for x in 0..w {
            let mut z = ((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let off = y * stride + x * 4;
            buf[off] = ((x * 5 + y * 3) as u8).wrapping_add((z & 0x3F) as u8);
            buf[off + 1] = ((x * 2 + y * 7) as u8).wrapping_add(((z >> 8) & 0x3F) as u8);
            buf[off + 2] = ((x * 9 + y * 4) as u8).wrapping_add(((z >> 16) & 0x3F) as u8);
            buf[off + 3] = alpha_fn(x, y);
        }
    }
    buf
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_turbojpeg_bgra_sets_alpha_0xff_strided_and_edges() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    for &(tw, th) in &[
        (16, 16),
        (17, 19),
        (31, 33),
        (64, 48),
        (128, 128),
        (255, 19),
        (256, 256),
    ] {
        let stride_px = tw + 13;
        let src = make_photo_bgra(stride_px, th + 5, stride_px * 4, |x, y| {
            ((x * 11 + y * 7) & 0xFE) as u8
        });
        let q85 = JpegQuality::new(85).unwrap();
        let jpeg_slot = Mutex::new(Vec::new());
        comp.pool.execute(1, |state| {
            let tile_ptr = unsafe { src.as_ptr().add((3 * stride_px + 7) * 4) };
            let out = unsafe {
                state
                    .compress_jpeg_strided_raw(
                        tile_ptr,
                        tw,
                        stride_px * 4,
                        th,
                        q85,
                        JpegSubsamp::Sub420,
                        false,
                    )
                    .unwrap()
            };
            *jpeg_slot.lock().unwrap() = out;
        });
        let jpeg = jpeg_slot.into_inner().unwrap();
        // Compare strided encode bit-for-bit against packed encode.
        let mut packed = vec![0u8; tw * th * 4];
        for ry in 0..th {
            let s = ((3 + ry) * stride_px + 7) * 4;
            packed[ry * tw * 4..(ry + 1) * tw * 4].copy_from_slice(&src[s..s + tw * 4]);
        }
        let jpeg_packed_slot = Mutex::new(Vec::new());
        comp.pool.execute(1, |state| {
            state.jpeg_pixels.resize(packed.len(), 0);
            state.jpeg_pixels[..packed.len()].copy_from_slice(&packed);
            let out = state
                .compress_jpeg_from_scratch(tw, th, q85, JpegSubsamp::Sub420, false)
                .unwrap();
            *jpeg_packed_slot.lock().unwrap() = out;
        });
        let jpeg_packed = jpeg_packed_slot.into_inner().unwrap();
        assert_eq!(
            jpeg, jpeg_packed,
            "strided vs packed JPEG mismatch {tw}x{th}"
        );

        // Decode strided into a poisoned canvas (both aligned and +4 unaligned)
        // and verify every decoded pixel's byte 3 is 0xFF and surrounding
        // sentinel bytes are completely untouched.
        for &x_off in &[8usize, 9usize] {
            let dst_stride_px = tw + x_off + 11;
            let dst_h = th + 4;
            let canvas_cell = Mutex::new(vec![0x5Au8; dst_h * dst_stride_px * 4]);
            decomp.pool.execute(1, |state| {
                let mut canvas = canvas_cell.lock().unwrap();
                let dst_ptr = unsafe { canvas.as_mut_ptr().add((2 * dst_stride_px + x_off) * 4) };
                unsafe {
                    state
                        .decompress_jpeg_into_raw(&jpeg, q85, tw, th, dst_ptr, dst_stride_px * 4)
                        .unwrap();
                }
            });
            let canvas = canvas_cell.into_inner().unwrap();
            for y in 0..dst_h {
                for x in 0..dst_stride_px {
                    let off = (y * dst_stride_px + x) * 4;
                    if (2..2 + th).contains(&y) && (x_off..x_off + tw).contains(&x) {
                        assert_eq!(
                            canvas[off + 3],
                            0xFF,
                            "BGRA byte 3 != 0xFF at ({x},{y}) for {tw}x{th} x_off={x_off}"
                        );
                    } else {
                        assert_eq!(
                            &canvas[off..off + 4],
                            &[0x5A; 4],
                            "strided decode overwrote out-of-rect pixel ({x},{y}) for {tw}x{th}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_strided_jpeg_corners_edges_and_alpha() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();
    let mode = CompressionMode::Hybrid {
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };

    // Cover:
    // - 533x301 with padded stride (`+12` bytes): exercises all 4 corners,
    //   non-right-edge bottom tile `(0, 256, 256, 45)`, middle bottom tile
    //   `(256, 256, 256, 45)`, and bottom-right corner `(512, 256, 21, 45)`.
    // - 512x512 mixed Split tiles (top-left solid, top-right photo,
    //   bottom-left palette, bottom-right photo) so cached & uncached
    //   Split JPEG quadrant decoding runs at non-zero quadrant offsets.
    let cases: &[(usize, usize, usize, BufferFormat, u8)] = &[
        (533, 301, 533 * 4, BufferFormat::Xrgb8888, 0),
        (533, 301, 533 * 4 + 12, BufferFormat::Xrgb8888, 0),
        (533, 301, 533 * 4, BufferFormat::Argb8888, 1), // opaque 0xFF
        (533, 301, 533 * 4 + 12, BufferFormat::Argb8888, 2), // constant 0x7E
        (533, 301, 533 * 4 + 12, BufferFormat::Argb8888, 3), // varying alpha
        (512, 512, 512 * 4, BufferFormat::Xrgb8888, 4), // mixed Split Xrgb
        (512, 512, 512 * 4, BufferFormat::Argb8888, 5), // mixed Split translucent
    ];

    for &(w, h, stride, format, kind) in cases {
        let mut src = match kind {
            0 => make_photo_bgra(w, h, stride, |x, y| ((x + y) & 0xFF) as u8),
            1 => make_photo_bgra(w, h, stride, |_, _| 0xFF),
            2 => make_photo_bgra(w, h, stride, |_, _| 0x7E),
            3 => make_photo_bgra(w, h, stride, |x, y| {
                0x20u8.wrapping_add(((x * 3 + y * 5) & 0xDF) as u8)
            }),
            4 | 5 => {
                let mut buf = make_photo_bgra(w, h, stride, |x, y| {
                    if kind == 4 {
                        0xFF
                    } else {
                        0x40u8.wrapping_add(((x + y * 3) & 0xBF) as u8)
                    }
                });
                // Make top-left 128x128 quadrant of each 256x256 tile solid
                // and bottom-left 128x128 a 4-color palette to force Split!
                for ty in (0..h).step_by(256) {
                    for tx in (0..w).step_by(256) {
                        for ry in 0..128 {
                            for rx in 0..128 {
                                let off = (ty + ry) * stride + (tx + rx) * 4;
                                let a = if kind == 4 { 0xFF } else { 0xE0 };
                                buf[off..off + 4].copy_from_slice(&[0xF0, 0xF0, 0xF0, a]);
                                let off2 = (ty + 128 + ry) * stride + (tx + rx) * 4;
                                let c = ((rx ^ ry) & 3) as u8 * 60;
                                buf[off2..off2 + 4].copy_from_slice(&[c, c, 0x20, a]);
                            }
                        }
                    }
                }
                buf
            },
            _ => unreachable!(),
        };
        // Zero stride padding bytes so comparison matches zeroed shadow padding.
        if stride > w * 4 {
            for y in 0..h {
                src[y * stride + w * 4..(y + 1) * stride].fill(0);
            }
        }
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let p = src.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, src.len()) };

        // 1. Stateless bounce path (`shadow_out = None`) produces baseline wire & pixels.
        let stateless_tiles = filter_and_compress(bp, meta, mode, &mut comp);
        let mut stateless_out = vec![0xAAu8; src.len()];
        decompress_and_unfilter(&stateless_tiles, &mut decomp, &mut stateless_out).unwrap();

        // 2. Owned-shadow cold-fill + cached decode must produce bit-identical
        //    wire tiles AND bit-identical decoded pixels (and exact lossless alpha!).
        for use_cache in [false, true] {
            let mut shadow = ShadowBuffer::new();
            let mut srv_cache = ServerTileCache::new();
            let mut cli_cache = ClientTileCache::new();
            let mut stream_opt = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                Some(&mut shadow),
                use_cache.then_some(&mut srv_cache),
                &mut comp,
                |s| stream_opt = Some(s),
            );
            let mut wire = Vec::new();
            stream_opt.unwrap().framed_write(&mut wire).unwrap();

            let read_stream = |wire_bytes: &[u8]| -> ValidatedTileStream {
                let mut stream_opt = None;
                let mut rdr = wire_bytes;
                CompressedTileStream::read_from_stream(&mut rdr, |s| {
                    stream_opt = Some(s);
                    Ok(())
                })
                .unwrap();
                ValidatedTileStream::new(stream_opt.unwrap()).unwrap()
            };
            let validated = read_stream(&wire);

            // Test at both 64B-aligned and +4 unaligned destination offsets.
            let mut out_storage = vec![0xCCu8; src.len() + 68];
            let aligned_off = (64 - (out_storage.as_ptr() as usize & 63)) & 63;
            for &byte_off in &[aligned_off, aligned_off + 4] {
                let mut cc = ClientTileCache::new();
                let validated2 = read_stream(&wire);
                let out = &mut out_storage[byte_off..byte_off + src.len()];
                out.fill(0x55);
                decompress_and_unfilter_streaming(
                    validated2,
                    &mut decomp,
                    out,
                    use_cache.then_some(&mut cc),
                )
                .unwrap();
                for y in 0..h {
                    for x in 0..w {
                        let off = y * stride + x * 4;
                        assert_eq!(
                            &out[off..off + 4],
                            &stateless_out[off..off + 4],
                            "strided vs stateless pixel mismatch ({x},{y}) kind={kind} cache={use_cache} off={byte_off}"
                        );
                        let expected_a = if format == BufferFormat::Xrgb8888 {
                            0xFF
                        } else {
                            src[off + 3]
                        };
                        assert_eq!(
                            out[off + 3],
                            expected_a,
                            "alpha mismatch ({x},{y}) kind={kind} cache={use_cache}"
                        );
                    }
                }
            }

            // Also test incremental Phase-B strided encode/decode after mutating bottom-right.
            let mut out_main = vec![0u8; src.len()];
            decompress_and_unfilter_streaming(
                validated,
                &mut decomp,
                &mut out_main,
                use_cache.then_some(&mut cli_cache),
            )
            .unwrap();
            let mut src2 = src.clone();
            for y in (h - 40)..h {
                for x in (w - 40)..w {
                    let off = y * stride + x * 4;
                    src2[off] ^= 0x33;
                    src2[off + 1] ^= 0x55;
                    src2[off + 2] ^= 0x11;
                    if format == BufferFormat::Argb8888 && matches!(kind, 3 | 5) {
                        src2[off + 3] ^= 0x22;
                    }
                }
            }
            let p2 = src2.as_ptr();
            let bp2 = unsafe { BufferPointer::new(&p2, src2.len()) };
            let mut inc_stream = None;
            let res = filter_and_compress_incremental_streaming(
                bp2,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                None,
                &mut shadow,
                use_cache.then_some(&mut srv_cache),
                &mut comp,
                |s| inc_stream = Some(s),
            );
            assert!(!res.is_unchanged());
            let mut wire2 = Vec::new();
            inc_stream.unwrap().framed_write(&mut wire2).unwrap();
            let val2 = read_stream(&wire2);
            decompress_and_unfilter_streaming(
                val2,
                &mut decomp,
                &mut out_main,
                use_cache.then_some(&mut cli_cache),
            )
            .unwrap();
            for y in 0..h {
                for x in 0..w {
                    let off = y * stride + x * 4;
                    let expected_a = if format == BufferFormat::Xrgb8888 {
                        0xFF
                    } else {
                        src2[off + 3]
                    };
                    assert_eq!(
                        out_main[off + 3],
                        expected_a,
                        "incremental alpha mismatch ({x},{y}) kind={kind} cache={use_cache}"
                    );
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_hybrid_l2_cache_hit_across_adaptive_quality_shifts() {
    let w = 256usize;
    let h = 256usize;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut frame_a = vec![0u8; w * h * 4];
    let mut frame_b = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            frame_a[off] = ((x * 3 + y * 5) ^ ((x * y) >> 4)) as u8;
            frame_a[off + 1] = ((x * 7 + y * 2 + 41) ^ ((x + y) >> 1)) as u8;
            frame_a[off + 2] = ((x * 2 + y * 9 + 83) ^ (x.wrapping_mul(13) >> 3)) as u8;
            frame_a[off + 3] = 0xFF;

            frame_b[off] = ((x * 11 + y * 3 + 19) ^ ((x * y) >> 3)) as u8;
            frame_b[off + 1] = ((x * 5 + y * 13 + 7) ^ (y >> 1)) as u8;
            frame_b[off + 2] = ((x * 17 + y * 7 + 53) ^ (x >> 1)) as u8;
            frame_b[off + 3] = 0xFF;
        }
    }

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mut shadow = ShadowBuffer::new();
    let mut srv_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
    // `L1 = 0` forces every cache hit to re-decode the compressed L2
    // `LeafPayload::Jpeg` slot using its self-contained `quality` byte.
    let mut cli_cache = ClientTileCache::with_budgets(0, TileCacheConfig::DEFAULT);

    let q70 = JpegQuality::new(70).unwrap();
    let mode_q90 = CompressionMode::Hybrid {
        quality: JpegQuality::DEFAULT,
        subsamp: JpegSubsamp::Sub444,
    };
    let mode_q70 = CompressionMode::Hybrid {
        quality: q70,
        subsamp: JpegSubsamp::Sub420,
    };

    let run_frame = |src: &[u8],
                     mode: CompressionMode,
                     full: bool,
                     shadow: &mut ShadowBuffer,
                     srv_cache: &mut ServerTileCache,
                     cli_cache: &mut ClientTileCache,
                     comp: &mut ShardingCompressor,
                     decomp: &mut ShardingDecompressor,
                     out: &mut [u8]|
     -> Vec<CompressedTile> {
        let p = src.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, src.len()) };
        let mut streamed = None;
        if full {
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                Some(shadow),
                Some(srv_cache),
                comp,
                |s| streamed = Some(s),
            );
        } else {
            let res = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                mode,
                None,
                shadow,
                Some(srv_cache),
                comp,
                |s| streamed = Some(s),
            );
            assert!(!res.is_unchanged());
        }
        let mut wire = Vec::new();
        streamed.unwrap().framed_write(&mut wire).unwrap();

        let mut rdr = wire.as_slice();
        let mut inspect_stream = None;
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            inspect_stream = Some(s);
            Ok(())
        })
        .unwrap();
        let wire_tiles: Vec<CompressedTile> = inspect_stream
            .unwrap()
            .tiles
            .into_iter()
            .map(Result::unwrap)
            .collect();

        let mut rdr2 = wire.as_slice();
        let mut read_back = None;
        CompressedTileStream::read_from_stream(&mut rdr2, |s| {
            read_back = Some(s);
            Ok(())
        })
        .unwrap();
        let val = ValidatedTileStream::new(read_back.unwrap()).unwrap();
        decompress_and_unfilter_streaming(val, decomp, out, Some(cli_cache)).unwrap();
        wire_tiles
    };

    let mut out1 = vec![0u8; frame_a.len()];
    let tiles1 = run_frame(
        &frame_a,
        mode_q90,
        true,
        &mut shadow,
        &mut srv_cache,
        &mut cli_cache,
        &mut comp,
        &mut decomp,
        &mut out1,
    );
    assert_matches!(
        tiles1[0].payload,
        TilePayload::Leaf(LeafPayload::Jpeg {
            quality: JpegQuality::DEFAULT,
            ..
        })
    );
    assert!(tiles1[0].cache_put.is_some());

    // Frame 2 switches to Q70, moving the single decompressor worker's cached
    // DQT table from Q90 to Q70.
    let mut out2 = out1.clone();
    let tiles2 = run_frame(
        &frame_b,
        mode_q70,
        false,
        &mut shadow,
        &mut srv_cache,
        &mut cli_cache,
        &mut comp,
        &mut decomp,
        &mut out2,
    );
    assert_matches!(
        tiles2[0].payload,
        TilePayload::Leaf(LeafPayload::Jpeg { quality, .. }) if quality == q70
    );

    // Frame 3 returns to `frame_a` while still in Q70 mode: must hit the L2
    // Q90 slot and re-decode bit-identically to Frame 1.
    let mut out3 = out2.clone();
    let tiles3 = run_frame(
        &frame_a,
        mode_q70,
        false,
        &mut shadow,
        &mut srv_cache,
        &mut cli_cache,
        &mut comp,
        &mut decomp,
        &mut out3,
    );
    assert_matches!(tiles3[0].payload, TilePayload::CacheHit(_));
    assert_eq!(out3, out1);
}

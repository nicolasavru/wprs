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

use std::num::NonZeroUsize;

use super::assert_canvas_matches_frame;
use super::fill_smooth_photo;
use super::make_textured_document;
use super::rect_psnr_rgb;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ClientTileCache;
use crate::filtering::FrameHints;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::SlotCopyRegion;
use crate::filtering::TranslationHint;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rect_in_place;
use crate::filtering::apply_copy_rect_in_place_parallel;
use crate::filtering::apply_copy_rects_in_place;
use crate::filtering::apply_copy_rects_in_place_parallel;
use crate::filtering::arch;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::detect_copy_rects;
use crate::filtering::detect_copy_rects_with_hints;
use crate::filtering::encode::filter_and_compress_incremental_streaming_impl;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::filter_and_compress_incremental_streaming_with_hints;
use crate::filtering::padded_stride_bytes;
use crate::filtering::scroll;
use crate::serialization::ClientId;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;

fn blit_doc_window(dst: &mut [u8], doc: &[u8], stride: usize, rect: TileRect, doc_y0: usize) {
    let x_bytes = rect.x as usize * 4;
    let row_bytes = rect.w as usize * 4;
    for ry in 0..rect.h as usize {
        let src_off = (doc_y0 + ry) * stride + x_bytes;
        let dst_off = (rect.y as usize + ry) * stride + x_bytes;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&doc[src_off..src_off + row_bytes]);
    }
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_blit_full_window_up_and_down_and_wire_reduction() {
    with_test_codec(|compressor, decompressor| {
        let width = 1024usize;
        let height = 768usize;
        for (format, pad) in [
            (BufferFormat::Xrgb8888, 0usize),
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
            let doc = make_textured_document(width, height + 600, stride, format);
            let full_rect = TileRect {
                x: 0,
                y: 0,
                w: width as u32,
                h: height as u32,
            };

            let mut scroll_y = 200usize;
            let mut frame = vec![0xBBu8; len];
            blit_doc_window(&mut frame, &doc, stride, full_rect, scroll_y);

            let mut shadow = ShadowBuffer::new();
            let mut canvas = vec![0xCCu8; len];

            // Initial full frame.
            let full_wire_len = {
                let ptr = frame.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                let mut streaming = None;
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(2),
                    meta,
                    CompressionMode::Lossless,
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
                decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None)
                    .unwrap();
                wire.len()
            };
            assert_canvas_matches_frame(&canvas, &frame, meta, 0xCC);

            // Scroll up (content moves up -> dy < 0) and down (content moves down -> dy > 0).
            for (delta_doc, expected_dy) in [(36isize, -36i32), (120, -120), (-120, 120)] {
                scroll_y = (scroll_y as isize + delta_doc) as usize;
                blit_doc_window(&mut frame, &doc, stride, full_rect, scroll_y);
                // Perturb X byte on Xrgb8888 to confirm detector ignores it.
                if format == BufferFormat::Xrgb8888 {
                    for y in 0..height {
                        for x in 0..width {
                            frame[y * stride + x * 4 + 3] ^= 0x5A;
                        }
                    }
                }

                let ptr = frame.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                let mut streaming = None;
                let diff = filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(2),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    None,
                    compressor,
                    |s| streaming = Some(s),
                );
                assert_eq!(
                    diff.copy_rects.len(),
                    1,
                    "expected 1 CopyRect to be detected"
                );
                let sr = diff.copy_rects[0];
                assert_eq!(sr.dx(), 0, "format={format:?} pad={pad}");
                assert_eq!(
                    sr.dy(),
                    i64::from(expected_dy),
                    "format={format:?} pad={pad}"
                );

                let mut wire = Vec::new();
                streaming.unwrap().framed_write(&mut wire).unwrap();
                assert!(
                    wire.len() * 5 < full_wire_len,
                    "expected >5x wire reduction for dy={expected_dy}: scroll={} B vs full={} B",
                    wire.len(),
                    full_wire_len
                );

                let mut rx = None;
                let mut rdr = wire.as_slice();
                CompressedTileStream::read_from_stream(&mut rdr, |s| {
                    rx = Some(s);
                    Ok(())
                })
                .unwrap();
                assert!(rdr.is_empty());
                let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
                let wire_crs = validated.copy_rects().to_vec();
                assert_eq!(wire_crs, vec![sr]);
                apply_copy_rects_in_place(&mut canvas, stride, &wire_crs);
                decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None)
                    .unwrap();
                assert_canvas_matches_frame(&canvas, &frame, meta, 0xCC);
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_blit_split_pane_with_sidebar_header_and_scrollbar_overlay() {
    with_test_codec(|compressor, decompressor| {
        let width = 1280usize;
        let height = 800usize;
        let stride = width * 4;
        let len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        let sidebar_w = 260usize;
        let header_h = 64usize;
        let footer_h = 32usize;
        let scrollbar_w = 16usize;
        let pane_rect = TileRect {
            x: sidebar_w as u32,
            y: header_h as u32,
            w: (width - sidebar_w - scrollbar_w) as u32,
            h: (height - header_h - footer_h) as u32,
        };

        let doc = make_textured_document(width, height + 500, stride, BufferFormat::Xrgb8888);

        let render_split_frame = |scroll_y: usize| -> Vec<u8> {
            let mut buf = vec![0u8; len];
            // Fixed header + sidebar + footer chrome with rich distinct pixels.
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    buf[off] = ((x * 5 + y * 3) & 0xFF) as u8;
                    buf[off + 1] = ((x * 2 + y * 7 + 40) & 0xFF) as u8;
                    buf[off + 2] = ((x * 11 + y * 13 + 80) & 0xFF) as u8;
                    buf[off + 3] = 0xFF;
                }
            }
            // Scrolling content pane.
            blit_doc_window(&mut buf, &doc, stride, pane_rect, scroll_y);

            // Fixed scrollbar track + moving thumb at the right edge.
            let thumb_y = header_h + (scroll_y / 3).min(pane_rect.h as usize - 80);
            for y in header_h..(height - footer_h) {
                let is_thumb = (thumb_y..thumb_y + 80).contains(&y);
                let px = if is_thumb {
                    [110, 110, 120, 0xFF]
                } else {
                    [225, 225, 230, 0xFF]
                };
                for x in (width - scrollbar_w)..width {
                    let off = y * stride + x * 4;
                    buf[off..off + 4].copy_from_slice(&px);
                }
            }

            // Fixed floating overlay badge inside the scrolling pane.
            for y in 350..410 {
                for x in 700..760 {
                    let off = y * stride + x * 4;
                    buf[off..off + 4].copy_from_slice(&[20, 120, 230, 0xFF]);
                }
            }
            buf
        };

        let mut scroll_y = 100usize;
        let frame0 = render_split_frame(scroll_y);
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0xEEu8; len];
        {
            let ptr = frame0.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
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
        assert_canvas_matches_frame(&canvas, &frame0, meta, 0xEE);

        for (delta_doc, expected_dy) in [(48isize, -48i32), (-64, 64)] {
            scroll_y = (scroll_y as isize + delta_doc) as usize;
            let next = render_split_frame(scroll_y);
            let ptr = next.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let mut streaming = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                None,
                compressor,
                |s| streaming = Some(s),
            );
            assert_eq!(
                diff.copy_rects.len(),
                1,
                "expected split-pane CopyRect to be detected"
            );
            let sr = diff.copy_rects[0];
            assert_eq!(sr.dx(), 0);
            assert_eq!(sr.dy(), i64::from(expected_dy));
            let fp = sr.footprint();
            // Must stay strictly outside fixed sidebar and header/footer.
            assert!(fp.x >= sidebar_w as u32);
            assert!(fp.x + fp.w <= (width - scrollbar_w) as u32);
            assert!(fp.y >= header_h as u32);
            assert!(fp.y + fp.h <= (height - footer_h) as u32);

            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            apply_copy_rects_in_place(&mut canvas, stride, validated.copy_rects());
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
            assert_canvas_matches_frame(&canvas, &next, meta, 0xEE);
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_blit_hybrid_textsafe_zero_generation_loss() {
    with_test_codec(|compressor, decompressor| {
        let width = 1024usize;
        let height = 768usize;
        let stride = width * 4;
        let len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mode = CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        };

        // Build a tall mixed document: left half crisp UI text, right half smooth photo.
        let doc_h = height + 256;
        let mut doc = make_textured_document(width, doc_h, stride, BufferFormat::Xrgb8888);
        fill_smooth_photo(
            &mut doc,
            width,
            TileRect {
                x: 512,
                y: 0,
                w: 512,
                h: doc_h as u32,
            },
            0xFF,
        );

        let full_rect = TileRect {
            x: 0,
            y: 0,
            w: width as u32,
            h: height as u32,
        };
        let mut frame = vec![0u8; len];
        blit_doc_window(&mut frame, &doc, stride, full_rect, 0);
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        // Frame 1: full Hybrid encode.
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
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
        let canvas_f1 = canvas.clone();

        // Frame 2: scroll down by 64 rows (`dy = -64`).
        blit_doc_window(&mut frame, &doc, stride, full_rect, 64);
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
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
            assert_eq!(diff.copy_rects.len(), 1, "expected Hybrid CopyRect");
            let sr = diff.copy_rects[0];
            assert_eq!(sr.dx(), 0);
            assert_eq!(sr.dy(), -64);

            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            apply_copy_rects_in_place(&mut canvas, stride, validated.copy_rects());
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }

        // Scrolled photo pixels (`x >= 512, y < 640`) must be BYTE-IDENTICAL to
        // Frame 1 shifted up by 64 rows -> zero generation loss!
        for y in 0..640usize {
            for x in 512..width {
                let dst = (y * width + x) * 4;
                let src = ((y + 64) * width + x) * 4;
                assert_eq!(
                    &canvas[dst..dst + 4],
                    &canvas_f1[src..src + 4],
                    "generation loss on scrolled Hybrid photo at ({x},{y})"
                );
            }
        }
        // Newly exposed bottom photo strip (`y = 704..768, x >= 512`) decodes with high PSNR.
        assert!(
            rect_psnr_rgb(
                &frame,
                &canvas,
                width,
                TileRect {
                    x: 512,
                    y: 704,
                    w: 512,
                    h: 64
                }
            ) >= 34.0
        );
        // Left UI text half stays bit-exact (`PSNR == inf`).
        assert!(
            rect_psnr_rgb(
                &frame,
                &canvas,
                width,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 512,
                    h: height as u32
                }
            )
            .is_infinite()
        );
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_blit_non_scroll_no_false_positives_and_zero_tile_scroll() {
    with_test_codec(|compressor, decompressor| {
        let width = 640usize;
        let height = 512usize;
        let stride = width * 4;
        let len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        // 1. Solid color fill (unchanged and solid red -> solid blue) -> empty.
        let solid_a: Vec<u8> = [10u8, 20, 30, 0xFF].repeat(width * height);
        let solid_b: Vec<u8> = [40u8, 50, 60, 0xFF].repeat(width * height);
        for (prev, curr) in [(&solid_a, &solid_a), (&solid_a, &solid_b)] {
            let ptr = curr.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            assert!(detect_copy_rects(bp, prev, meta, None).is_empty());
        }

        // 2. Static textured frame -> empty.
        let doc = make_textured_document(width, height + 200, stride, BufferFormat::Xrgb8888);
        let f0 = doc[..len].to_vec();
        {
            let ptr = f0.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            assert!(detect_copy_rects(bp, &f0, meta, None).is_empty());
        }

        // 3. Random noise (unrelated full-frame repaint) -> empty.
        let mut noise = vec![0u8; len];
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        for chunk in noise.as_chunks_mut::<8>().0 {
            prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = prng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
        }
        {
            let ptr = noise.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            assert!(detect_copy_rects(bp, &f0, meta, None).is_empty());
        }

        // 4. Small typing update (200x24 box) -> empty.
        let mut typed = f0.clone();
        for y in 100..124 {
            for x in 80..280 {
                let off = y * stride + x * 4;
                typed[off] ^= 0x55;
                typed[off + 1] ^= 0x33;
            }
        }
        {
            let ptr = typed.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            assert!(detect_copy_rects(bp, &f0, meta, None).is_empty());
        }

        // 5. Partial RowBand shorter than 256 rows -> empty even if buffer scrolled.
        let f_scrolled = doc[32 * stride..32 * stride + len].to_vec();
        {
            let ptr = f_scrolled.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let short_band = [RowBand { y0: 100, y1: 300 }];
            assert!(detect_copy_rects(bp, &f0, meta, Some(&short_band)).is_empty());
            // Small dimensions `< 256` -> empty.
            let small_meta = BufferMetadata {
                width: 240,
                height: 512,
                stride: 240 * 4,
                format: BufferFormat::Xrgb8888,
            };
            assert!(detect_copy_rects(bp, &f0, small_meta, None).is_empty());
        }

        // 6. Zero-dirty-tile scroll: newly exposed bottom rows match the old
        //    bottom rows (solid white footer below scrolled text), so after
        //    ScrollRect is applied `dirty_tiles` is EMPTY — frame must still be
        //    emitted and reconstruct bit-exactly!
        let mut z_prev = vec![0xFFu8; len];
        // Put unique text in rows 64..448, solid white in 0..64 and 448..512.
        z_prev[64 * stride..448 * stride].copy_from_slice(&doc[0..384 * stride]);
        let mut z_curr = vec![0xFFu8; len];
        // Scroll up by 32 rows: text moves to 32..416; rows 416..512 are all white
        // (matching rows 448..512 in z_prev!).
        z_curr[32 * stride..416 * stride].copy_from_slice(&doc[0..384 * stride]);

        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0xFFu8; len];
        {
            let ptr = z_prev.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(2),
                meta,
                CompressionMode::Lossless,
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
        let ptr = z_curr.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, len) };
        let mut streaming = None;
        let diff = filter_and_compress_incremental_streaming(
            bp,
            ClientId(1),
            WlSurfaceId(2),
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            None,
            compressor,
            |s| streaming = Some(s),
        );
        assert!(!diff.is_unchanged());
        assert_eq!(diff.copy_rects.len(), 1, "expected 1 CopyRect");
        assert_eq!(diff.copy_rects[0].dx(), 0);
        assert_eq!(diff.copy_rects[0].dy(), -32);
        let mut wire = Vec::new();
        streaming.unwrap().framed_write(&mut wire).unwrap();
        let mut rx = None;
        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
            rx = Some(s);
            Ok(())
        })
        .unwrap();
        let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
        apply_copy_rects_in_place(&mut canvas, stride, validated.copy_rects());
        decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        assert_canvas_matches_frame(&canvas, &z_curr, meta, 0xFF);
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_blit_parallel_replay_and_partial_row_bands() {
    with_test_codec(|compressor, decompressor| {
        // 1. Parallel column-stripe replay (`>= 512 KiB`) must match the
        //    serial implementation bit-for-bit across full-width,
        //    split-pane, padded-stride, up (`dy < 0`), and down (`dy > 0`)
        //    scrolls.
        let width = 1024usize;
        let height = 768usize;
        let stride = width * 4 + 32;
        let base = make_textured_document(width, height, stride, BufferFormat::Argb8888);
        for cr in [
            CopyRect {
                src_x: 0,
                src_y: 73,
                dst_x: 0,
                dst_y: 0,
                w: width as u32,
                h: height as u32 - 73,
            },
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 0,
                dst_y: 91,
                w: width as u32,
                h: height as u32 - 91,
            },
            CopyRect {
                src_x: 137,
                src_y: 48 + 45,
                dst_x: 137,
                dst_y: 48,
                w: 811,
                h: 680 - 45,
            },
            CopyRect {
                src_x: 137,
                src_y: 48,
                dst_x: 137,
                dst_y: 48 + 61,
                w: 811,
                h: 680 - 61,
            },
            // Pure horizontal same-row overlapping (left and right).
            CopyRect {
                src_x: 120,
                src_y: 40,
                dst_x: 40,
                dst_y: 40,
                w: 800,
                h: 680,
            },
            CopyRect {
                src_x: 40,
                src_y: 40,
                dst_x: 140,
                dst_y: 40,
                w: 800,
                h: 680,
            },
            // 2D diagonal overlapping (all 4 sign combinations).
            CopyRect {
                src_x: 96,
                src_y: 64,
                dst_x: 32,
                dst_y: 16,
                w: 800,
                h: 640,
            },
            CopyRect {
                src_x: 32,
                src_y: 16,
                dst_x: 96,
                dst_y: 64,
                w: 800,
                h: 640,
            },
            // Disjoint floating panel drag.
            CopyRect {
                src_x: 20,
                src_y: 20,
                dst_x: 520,
                dst_y: 360,
                w: 440,
                h: 340,
            },
        ] {
            let mut serial = base.clone();
            let mut parallel = base.clone();
            apply_copy_rect_in_place(&mut serial, stride, cr);
            apply_copy_rect_in_place_parallel(&mut parallel, stride, cr, decompressor);
            assert_eq!(parallel, serial, "parallel mismatch for {cr:?}");
        }

        // 2. Partial RowBands combining a `< 8`-row `Strip1D` top band and
        //    a scrolling `>= 256`-row `RowBand2D` band in the same
        //    incremental commit (tests mixed outside-scroll + fused
        //    scroll-column worker tasks).
        let stride0 = width * 4;
        let len0 = height * stride0;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride0 as i32,
            format: BufferFormat::Argb8888,
        };
        let doc = make_textured_document(width, height + 300, stride0, BufferFormat::Argb8888);
        let mut frame = doc[..len0].to_vec();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len0];
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len0) };
            let mut streaming = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(7),
                meta,
                CompressionMode::Lossless,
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

        let bands = [RowBand { y0: 0, y1: 4 }, RowBand { y0: 64, y1: 640 }];
        for (delta_doc, expected_dy) in [(48isize, -48i32), (-48, 48)] {
            // Mutate the `< 8`-row top strip band.
            for y in 0..4 {
                for x in 0..160 {
                    let off = y * stride0 + x * 4;
                    frame[off] ^= 0x5A;
                    frame[off + 2] ^= 0xA5;
                }
            }
            // Scroll only rows `64..640` (within the second band).
            let doc_y0 = if delta_doc > 0 { 64 + 48usize } else { 64usize };
            let band_rect = TileRect {
                x: 120,
                y: 64,
                w: width as u32 - 140,
                h: 640 - 64,
            };
            blit_doc_window(&mut frame, &doc, stride0, band_rect, doc_y0);

            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len0) };
            let mut streaming = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(7),
                meta,
                CompressionMode::Lossless,
                Some(&bands),
                &mut shadow,
                None,
                compressor,
                |s| streaming = Some(s),
            );
            assert_eq!(
                diff.copy_rects.len(),
                1,
                "expected CopyRect inside partial RowBand"
            );
            let sr = diff.copy_rects[0];
            assert_eq!(sr.dx(), 0);
            assert_eq!(sr.dy(), i64::from(expected_dy));
            let fp = sr.footprint();
            assert!(fp.y >= 64 && fp.y + fp.h <= 640);
            let mut wire = Vec::new();
            streaming.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            apply_copy_rects_in_place_parallel(
                &mut canvas,
                stride0,
                validated.copy_rects(),
                decompressor,
            );
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
            assert_canvas_matches_frame(&canvas, &frame, meta, 0);
        }
    });
}
#[test]
fn test_scroll_probes_and_row_blit_cross_tier_parity() {
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    // 1. `detect_scroll_rect_with_tier` parity across all supported tiers
    //    for scrolling (`Xrgb8888`/`Argb8888`, up/down, split-pane) and
    //    non-scrolling (unchanged, alpha-only XRGB, typing, solid fill, tab
    //    switch) frames.
    //    Under Miri, run a compact 304x288 subset (`>= MIN_COPY_DIM` with
    //    16px-aligned interior split pane) using fast block-stamped unique rows
    //    so Miri exercises the full detector across compiled tiers in seconds.
    let (width, height, extra_h) = if cfg!(miri) {
        (304usize, 288usize, 32usize)
    } else {
        (512usize, 400usize, 160usize)
    };
    let stride = width * 4 + 16;
    let doc = if cfg!(miri) {
        let mut buf = vec![0xAAu8; (height + extra_h) * stride];
        // 17 prime row templates guarantee every pixel differs across
        // shifts `12`/`16` (`% 17 != 0`), while per-64B tags keep every row's
        // 16px strip hash unique without generating 100k pixels one by one.
        let templates: Vec<Vec<u8>> = (0..17usize)
            .map(|t| {
                (0..width * 4)
                    .map(|i| {
                        ((i.wrapping_mul(37) ^ t.wrapping_mul(97) ^ (i >> 3).wrapping_mul(131))
                            & 0xFF) as u8
                    })
                    .collect()
            })
            .collect();
        for y in 0..(height + extra_h) {
            let row = &mut buf[y * stride..y * stride + width * 4];
            row.copy_from_slice(&templates[y % templates.len()]);
            let mut bx = 0usize;
            while bx < width * 4 {
                let h = (y as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((bx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let tag = (h ^ (h >> 30)).to_ne_bytes();
                let n = tag.len().min(width * 4 - bx);
                row[bx..bx + n].copy_from_slice(&tag[..n]);
                bx += 64;
            }
        }
        buf
    } else {
        make_textured_document(width, height + extra_h, stride, BufferFormat::Argb8888)
    };
    let prev = doc[..height * stride].to_vec();

    let make_split_scroll = |base: &[u8], dy: i32| -> Vec<u8> {
        let mut curr = base.to_vec();
        let (sx, sw, sy0, sh) = if cfg!(miri) {
            (16usize, 272usize, 8usize, 272usize)
        } else {
            (69usize, 365usize, 24usize, 352usize)
        };
        let shift = dy.unsigned_abs() as usize;
        let copy_h = sh - shift;
        if dy < 0 {
            for ry in 0..copy_h {
                let s = (sy0 + shift + ry) * stride + sx * 4;
                let d = (sy0 + ry) * stride + sx * 4;
                curr[d..d + sw * 4].copy_from_slice(&base[s..s + sw * 4]);
            }
            for ry in copy_h..sh {
                let s = (height + ry - copy_h) * stride + sx * 4;
                let d = (sy0 + ry) * stride + sx * 4;
                curr[d..d + sw * 4].copy_from_slice(&doc[s..s + sw * 4]);
            }
        } else {
            for ry in 0..copy_h {
                let s = (sy0 + ry) * stride + sx * 4;
                let d = (sy0 + shift + ry) * stride + sx * 4;
                curr[d..d + sw * 4].copy_from_slice(&base[s..s + sw * 4]);
            }
            for ry in 0..shift {
                let s = (height + ry) * stride + sx * 4;
                let d = (sy0 + ry) * stride + sx * 4;
                curr[d..d + sw * 4].copy_from_slice(&doc[s..s + sw * 4]);
            }
        }
        curr
    };

    let (up_dy, down_dy, split_up_dy, split_down_dy) = if cfg!(miri) {
        (16usize, 16usize, -12i32, 12i32)
    } else {
        (48usize, 52usize, -37i32, 43i32)
    };
    let mut curr_up = vec![0u8; height * stride];
    curr_up.copy_from_slice(&doc[up_dy * stride..(height + up_dy) * stride]);
    let mut curr_down = prev.clone();
    curr_down[down_dy * stride..height * stride]
        .copy_from_slice(&prev[..(height - down_dy) * stride]);
    curr_down[..down_dy * stride]
        .copy_from_slice(&doc[height * stride..(height + down_dy) * stride]);
    let curr_split_up = make_split_scroll(&prev, split_up_dy);
    let curr_split_down = if cfg!(miri) {
        Vec::new()
    } else {
        make_split_scroll(&prev, split_down_dy)
    };

    let curr_alpha_only = if cfg!(miri) {
        Vec::new()
    } else {
        let mut buf = prev.clone();
        for y in 0..height {
            for x in 0..width {
                buf[y * stride + x * 4 + 3] ^= 0x77;
            }
        }
        buf
    };
    let curr_typing = if cfg!(miri) {
        Vec::new()
    } else {
        let mut buf = prev.clone();
        for y in 100..118 {
            for x in 80..220 {
                buf[y * stride + x * 4] ^= 0x5A;
            }
        }
        buf
    };
    let curr_solid = if cfg!(miri) {
        Vec::new()
    } else {
        vec![0x42u8; height * stride]
    };
    let curr_tab_switch: Vec<u8> = if cfg!(miri) {
        Vec::new()
    } else {
        prev.iter().map(|&b| b.wrapping_add(0x6D) ^ 0x3C).collect()
    };

    let formats: &[BufferFormat] = if cfg!(miri) {
        &[BufferFormat::Argb8888]
    } else {
        &[BufferFormat::Xrgb8888, BufferFormat::Argb8888]
    };
    for &format in formats {
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format,
        };
        let cases: Vec<(&str, &[u8], Option<i32>)> = if cfg!(miri) {
            vec![
                ("full_up", &curr_up, Some(-(up_dy as i32))),
                ("split_up", &curr_split_up, Some(split_up_dy)),
                ("unchanged", &prev, None),
            ]
        } else {
            vec![
                ("full_up", &curr_up, Some(-(up_dy as i32))),
                ("full_down", &curr_down, Some(down_dy as i32)),
                ("split_up", &curr_split_up, Some(split_up_dy)),
                ("split_down", &curr_split_down, Some(split_down_dy)),
                ("unchanged", &prev, None),
                ("alpha_only", &curr_alpha_only, None),
                ("typing", &curr_typing, None),
                ("solid", &curr_solid, None),
                ("tab_switch", &curr_tab_switch, None),
            ]
        };
        for (name, curr_bytes, expected_dy) in cases {
            let p = curr_bytes.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, curr_bytes.len()) };
            let baseline = scroll::detect_copy_rects_with_tier(
                bp,
                &prev,
                meta,
                None,
                FrameHints::default(),
                tiers[0],
            );
            match expected_dy {
                Some(dy) => {
                    assert_eq!(
                        baseline.len(),
                        1,
                        "expected 1 copy_rect dy={dy} on {name} ({format:?})"
                    );
                    assert_eq!(baseline[0].dx(), 0, "unexpected dx on {name} ({format:?})");
                    assert_eq!(
                        baseline[0].dy(),
                        i64::from(dy),
                        "unexpected dy on {name} ({format:?})"
                    );
                },
                None => assert!(
                    baseline.is_empty(),
                    "false positive copy_rects on {name} ({format:?}): {baseline:?}"
                ),
            }
            for &tier in &tiers[1..] {
                let got = scroll::detect_copy_rects_with_tier(
                    bp,
                    &prev,
                    meta,
                    None,
                    FrameHints::default(),
                    tier,
                );
                assert_eq!(
                    got, baseline,
                    "tier={tier:?} vs {:?} mismatch on {name} ({format:?})",
                    tiers[0]
                );
            }
        }
    }

    // 2. Direct `scroll::copy_rect_rows` (both disjoint cross-slot and
    //    in-place scroll, streaming and temporal) parity across all
    //    supported tiers, odd widths, aligned/unaligned `rect.x`, padded
    //    strides, and every `dy` overlap/disjoint boundary.
    let rect_xs: &[u32] = if cfg!(miri) {
        &[0, 16]
    } else {
        &[0, 1, 3, 7, 8, 15, 16, 17]
    };
    let widths: Vec<u32> = if cfg!(miri) {
        vec![1, 16, 33]
    } else {
        (1u32..=65).chain([127, 128, 129, 255, 256]).collect()
    };
    let scroll_h = if cfg!(miri) { 20u32 } else { 36u32 };
    let dys: &[i32] = if cfg!(miri) {
        &[-1, 1, -10, 10, -19]
    } else {
        &[
            -1, 1, -7, 7, -12, // `|dy| == copy_h / 2` (`12 == 24 / 2`)
            12, -15, // `|dy| > copy_h / 2` yet still overlapping (`15 < 21`)
            15, -18, // `|dy| == copy_h` (exact disjoint boundary)
            18, -25, // `|dy| > copy_h` (strictly disjoint)
            25, -35, // `|dy| == height - 1` (`copy_h == 1`)
            35,
        ]
    };
    let stride_pads: &[usize] = if cfg!(miri) { &[0, 4] } else { &[0, 4, 20, 64] };
    for &stride_pad in stride_pads {
        for &rx in rect_xs {
            for &rw in &widths {
                let frame_w = rx as usize + rw as usize + 3;
                let frame_h = scroll_h as usize + 4;
                let st = frame_w * 4 + stride_pad;
                let base: Vec<u8> = (0..frame_h * st)
                    .map(|i| ((i * 29 + rw as usize * 7 + rx as usize) & 0xFF) as u8)
                    .collect();

                // Test disjoint cross-slot `copy_rect_rows` per tier (streaming + temporal).
                let src_other: Vec<u8> = (0..frame_h * st)
                    .map(|i| ((i * 41 + 9 + rx as usize) & 0xFF) as u8)
                    .collect();
                let mut ref_dst = base.clone();
                for r in 0..7usize {
                    let s = (1 + r) * st + rx as usize * 4;
                    let d = (2 + r) * st + rx as usize * 4;
                    ref_dst[d..d + rw as usize * 4]
                        .copy_from_slice(&src_other[s..s + rw as usize * 4]);
                }
                for &tier in &tiers {
                    for use_stream in [false, true] {
                        let mut dst = base.clone();
                        unsafe {
                            scroll::copy_rect_rows(
                                src_other.as_ptr(),
                                dst.as_mut_ptr(),
                                st,
                                rx as usize * 4,
                                rx as usize * 4,
                                rw as usize * 4,
                                1,
                                2,
                                7,
                                false,
                                true,
                                tier,
                                use_stream,
                            );
                        }
                        assert_eq!(
                            dst, ref_dst,
                            "disjoint copy_rect_rows mismatch tier={tier:?} stream={use_stream} rx={rx} rw={rw} pad={stride_pad}"
                        );
                    }
                }

                // Test streaming and temporal scroll-row blits.
                // Sweep all `dy` cases on representative widths and a fast
                // subset on the dense `1..=65` width sweep.
                let active_dys: &[i32] = if matches!(
                    rw,
                    1 | 7
                        | 15
                        | 16
                        | 17
                        | 31
                        | 32
                        | 33
                        | 63
                        | 64
                        | 65
                        | 127
                        | 128
                        | 129
                        | 255
                        | 256
                ) {
                    dys
                } else {
                    &[-1, 1, -12, 18, -25, 35]
                };
                for &dy in active_dys {
                    let shift = dy.unsigned_abs();
                    let move_up = dy < 0;
                    let src_y0 = if move_up { 2 + shift as usize } else { 2 };
                    let dst_y0 = if move_up { 2 } else { 2 + shift as usize };
                    let copy_h = scroll_h as usize - shift as usize;
                    let cr = CopyRect {
                        src_x: rx,
                        src_y: src_y0 as u32,
                        dst_x: rx,
                        dst_y: dst_y0 as u32,
                        w: rw,
                        h: copy_h as u32,
                    };
                    let mut expected = base.clone();
                    apply_copy_rect_in_place(&mut expected, st, cr);
                    let disjoint = shift as usize >= copy_h;
                    for &tier in &tiers {
                        for stream in [false, true] {
                            let mut buf = base.clone();
                            let p = buf.as_mut_ptr();
                            unsafe {
                                scroll::copy_rect_rows(
                                    p.cast_const(),
                                    p,
                                    st,
                                    rx as usize * 4,
                                    rx as usize * 4,
                                    rw as usize * 4,
                                    src_y0,
                                    dst_y0,
                                    copy_h,
                                    !move_up,
                                    disjoint,
                                    tier,
                                    stream,
                                );
                            }
                            assert_eq!(
                                buf, expected,
                                "copy_rect_rows mismatch tier={tier:?} stream={stream} cr={cr:?} pad={stride_pad}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_parallel_blit_cross_tier_parity() {
    let tiers = arch::Tier::supported_tiers();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();

    // Full-width and partial-pane parallel blits (`>= 512 KiB`) across
    // 64B-aligned and unaligned `x`, padded strides (`stride % 64 == 0` and
    // `stride % 64 != 0`), `3840`-wide 4K width, and every overlap/disjoint
    // `dy` regime (`|dy| == 1`, `< copy_h/2`, `== copy_h/2`, `> copy_h/2`
    // overlapping, `== copy_h` disjoint, `> copy_h` disjoint, `== height-1`).
    let geometries: &[(usize, usize, &[(u32, u32, u32, u32)])] = &[
        (
            320,
            1024 * 4,
            &[
                (0, 0, 1024, 320),
                (1, 8, 1007, 300),
                (3, 8, 993, 300),
                (7, 8, 977, 300),
                (8, 8, 960, 300),
                (15, 8, 945, 300),
                (16, 8, 944, 300),
                (17, 8, 943, 300),
            ],
        ),
        (
            320,
            1024 * 4 + 20, // `stride % 64 != 0`
            &[(0, 0, 1024, 320), (17, 12, 929, 296)],
        ),
        (
            160,
            3840 * 4, // 4K width, `2.46 MiB` (`>= 512 KiB`)
            &[(0, 0, 3840, 160), (773, 12, 3051, 140)],
        ),
    ];

    for &(fh, stride, rects) in geometries {
        let base: Vec<u8> = (0..fh * stride)
            .map(|i| ((i * 31 + (i >> 8) * 17) & 0xFF) as u8)
            .collect();
        for &(rx, ry, rw, rh) in rects {
            let h = rh as i32;
            let dys = [
                -1,
                1,
                -(h / 4),
                h / 4,
                -(h / 3), // `|dy| == copy_h / 2`
                h / 3,
                -(h * 2 / 5), // `|dy| > copy_h / 2`, still overlapping (`shift < copy_h`)
                h * 2 / 5,
                -(h / 2), // `|dy| == copy_h` (disjoint boundary)
                h / 2,
                -(h * 3 / 5), // `|dy| > copy_h` (disjoint horizontal bands)
                h * 3 / 5,
                -(h - 1), // `copy_h == 1`
                h - 1,
            ];
            for dy in dys {
                let shift = dy.unsigned_abs();
                let (src_y, dst_y) = if dy < 0 {
                    (ry + shift, ry)
                } else {
                    (ry, ry + shift)
                };
                let cr = CopyRect {
                    src_x: rx,
                    src_y,
                    dst_x: rx,
                    dst_y,
                    w: rw,
                    h: rh - shift,
                };
                let mut expected = base.clone();
                apply_copy_rect_in_place(&mut expected, stride, cr);
                for &tier in &tiers {
                    for stream in [false, true] {
                        let mut got = base.clone();
                        scroll::apply_copy_rect_in_place_parallel_with(
                            &mut got,
                            stride,
                            cr,
                            &mut decomp,
                            tier,
                            stream,
                        );
                        assert_eq!(
                            got, expected,
                            "parallel copy mismatch tier={tier:?} stream={stream} cr={cr:?} stride={stride}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_copy_frame_region_parallel_cross_tier_parity() {
    let tiers = arch::Tier::supported_tiers();
    let mut decomp_mt = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();
    let mut decomp_1t = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();

    // Exercise tiny (< 512 KiB serial), medium (>= 512 KiB parallel temporal),
    // and large (>= 12 MiB parallel NT streaming) across `Full`, `Rects`
    // (including overlapping, duplicate, empty, and skewed vertical layouts),
    // and `CopyRects` (1D, 2D diagonal, multi-pane, and odd padded stride).
    let w = 1029usize; // odd width -> padded stride 4160 (64B aligned, 44B pad)
    let h = 360usize;
    let stride = padded_stride_bytes(w).unwrap();
    assert_eq!(stride, 4160);
    let byte_len = h * stride; // ~1.43 MiB (> 512 KiB parallel threshold)
    let src: Vec<u8> = (0..byte_len)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 7)) & 0xFF) as u8)
        .collect();

    // 1. `Full`: tiny (below threshold) + parallel (> 512 KiB) + odd byte_len.
    for &len in &[0usize, 13, 64, 4096, byte_len - 19, byte_len] {
        for &tier in &tiers {
            for allow_stream in [false, true] {
                for decomp in [&mut decomp_1t, &mut decomp_mt] {
                    let mut dst = vec![0xA5u8; byte_len];
                    let copied = scroll::copy_frame_region_pool_with(
                        &src,
                        &mut dst,
                        len,
                        stride,
                        SlotCopyRegion::Full,
                        &mut decomp.pool,
                        tier,
                        allow_stream,
                    );
                    assert_eq!(copied, len);
                    assert_eq!(&dst[..len], &src[..len]);
                    assert!(dst[len..].iter().all(|&b| b == 0xA5));
                }
            }
        }
    }

    // 2. `Rects`: tiny, overlapping/duplicate, skewed (1 tiny top + large bottom),
    //    and empty rects mixed in.
    let rect_sets: &[&[TileRect]] = &[
        &[],
        &[TileRect {
            x: 91,
            y: 17,
            w: 13,
            h: 19,
        }],
        &[
            TileRect {
                x: 0,
                y: 0,
                w: 0,
                h: 50,
            },
            TileRect {
                x: 7,
                y: 5,
                w: 500,
                h: 220,
            },
            TileRect {
                x: 200,
                y: 80,
                w: 500,
                h: 220,
            }, // partial 2D overlap with previous rect!
            TileRect {
                x: 7,
                y: 5,
                w: 500,
                h: 220,
            }, // exact duplicate!
        ],
        &[
            TileRect {
                x: 3,
                y: 1,
                w: 16,
                h: 16,
            },
            TileRect {
                x: 0,
                y: 160,
                w: 1029,
                h: 200,
            }, // skewed heavy bottom band
        ],
    ];
    for &rects in rect_sets {
        let mut expected = vec![0x5Au8; byte_len];
        let mut exp_bytes = 0usize;
        for &r in rects {
            if r.w == 0 || r.h == 0 {
                continue;
            }
            let xb = r.x as usize * 4;
            let rb = r.w as usize * 4;
            for dy in 0..r.h as usize {
                let off = (r.y as usize + dy) * stride + xb;
                expected[off..off + rb].copy_from_slice(&src[off..off + rb]);
            }
            exp_bytes += r.h as usize * rb;
        }
        for &tier in &tiers {
            for allow_stream in [false, true] {
                for decomp in [&mut decomp_1t, &mut decomp_mt] {
                    let mut dst = vec![0x5Au8; byte_len];
                    let copied = scroll::copy_frame_region_pool_with(
                        &src,
                        &mut dst,
                        byte_len,
                        stride,
                        SlotCopyRegion::Rects(rects),
                        &mut decomp.pool,
                        tier,
                        allow_stream,
                    );
                    assert_eq!(copied, exp_bytes);
                    assert_eq!(
                        dst, expected,
                        "Rects mismatch tier={tier:?} stream={allow_stream}"
                    );
                }
            }
        }
    }

    // 3. `CopyRects`: 1D vertical, 1D horizontal, 2D diagonal, and 2-pane split.
    let copy_sets: &[&[CopyRect]] = &[
        &[CopyRect {
            src_x: 0,
            src_y: 48,
            dst_x: 0,
            dst_y: 0,
            w: 1029,
            h: 312,
        }],
        &[CopyRect {
            src_x: 73,
            src_y: 40,
            dst_x: 11,
            dst_y: 8,
            w: 940,
            h: 300,
        }],
        &[
            CopyRect {
                src_x: 0,
                src_y: 32,
                dst_x: 0,
                dst_y: 0,
                w: 480,
                h: 320,
            },
            CopyRect {
                src_x: 540,
                src_y: 16,
                dst_x: 500,
                dst_y: 16,
                w: 480,
                h: 320,
            },
        ],
    ];
    for &crs in copy_sets {
        let mut expected = vec![0x3Cu8; byte_len];
        let mut exp_bytes = 0usize;
        for &cr in crs {
            let sx = cr.src_x as usize * 4;
            let dx = cr.dst_x as usize * 4;
            let rb = cr.w as usize * 4;
            for dy in 0..cr.h as usize {
                let s = (cr.src_y as usize + dy) * stride + sx;
                let d = (cr.dst_y as usize + dy) * stride + dx;
                expected[d..d + rb].copy_from_slice(&src[s..s + rb]);
            }
            exp_bytes += cr.h as usize * rb;
        }
        for &tier in &tiers {
            for allow_stream in [false, true] {
                for decomp in [&mut decomp_1t, &mut decomp_mt] {
                    let mut dst = vec![0x3Cu8; byte_len];
                    let copied = scroll::copy_frame_region_pool_with(
                        &src,
                        &mut dst,
                        byte_len,
                        stride,
                        SlotCopyRegion::CopyRects(crs),
                        &mut decomp.pool,
                        tier,
                        allow_stream,
                    );
                    assert_eq!(copied, exp_bytes);
                    assert_eq!(
                        dst, expected,
                        "CopyRects mismatch tier={tier:?} stream={allow_stream}"
                    );
                }
            }
        }
    }

    // 4. Streaming threshold (`>= 12 MiB`) full + copy_rects + rects parity.
    let big_w = 2048usize;
    let big_h = 1600usize;
    let big_stride = big_w * 4;
    let big_len = big_h * big_stride; // 12.5 MiB > STREAM_SCROLL_MIN_BYTES
    let big_src: Vec<u8> = (0..big_len)
        .map(|i| ((i.wrapping_mul(17) ^ (i >> 9)) & 0xFF) as u8)
        .collect();
    for &tier in &tiers {
        let mut big_dst = vec![0xEEu8; big_len];
        assert_eq!(
            scroll::copy_frame_region_pool_with(
                &big_src,
                &mut big_dst,
                big_len,
                big_stride,
                SlotCopyRegion::Full,
                &mut decomp_mt.pool,
                tier,
                true,
            ),
            big_len
        );
        assert_eq!(big_dst, big_src, "big Full stream mismatch tier={tier:?}");

        big_dst.fill(0x11);
        let big_rect = TileRect {
            x: 0,
            y: 0,
            w: big_w as u32,
            h: big_h as u32,
        };
        assert_eq!(
            scroll::copy_frame_region_pool_with(
                &big_src,
                &mut big_dst,
                big_len,
                big_stride,
                SlotCopyRegion::Rects(&[big_rect]),
                &mut decomp_mt.pool,
                tier,
                true,
            ),
            big_len
        );
        assert_eq!(big_dst, big_src, "big Rects stream mismatch tier={tier:?}");
    }
}
fn make_textured_doc(doc_w: usize, doc_h: usize, seed: u64, has_alpha: bool) -> Vec<u8> {
    let mut d = vec![0u8; doc_w * doc_h * 4];
    for y in 0..doc_h {
        for x in 0..doc_w {
            let off = (y * doc_w + x) * 4;
            let mut z = (x as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_add(seed);
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 27;
            if ((z >> 40) & 3) == 0 {
                d[off] = (z & 0xFF) as u8;
                d[off + 1] = ((z >> 8) & 0xFF) as u8;
                d[off + 2] = ((z >> 16) & 0xFF) as u8;
            } else {
                d[off] = (232u8).wrapping_sub(((x / 40 + y / 24) & 31) as u8);
                d[off + 1] = (236u8).wrapping_sub(((x / 24 + y / 32) & 31) as u8);
                d[off + 2] = 242;
            }
            d[off + 3] = if has_alpha {
                0x80 | ((z >> 24) as u8 & 0x7F)
            } else {
                0xFF
            };
        }
    }
    d
}

fn blit_doc_sub(
    dst: &mut [u8],
    stride: usize,
    doc: &[u8],
    doc_w: usize,
    dst_xy: (usize, usize),
    wh: (usize, usize),
    src_xy: (usize, usize),
) {
    for y in 0..wh.1 {
        let src_off = ((src_xy.1 + y) * doc_w + src_xy.0) * 4;
        let dst_off = (dst_xy.1 + y) * stride + dst_xy.0 * 4;
        dst[dst_off..dst_off + wh.0 * 4].copy_from_slice(&doc[src_off..src_off + wh.0 * 4]);
    }
}

fn roundtrip_tile_stream(st: StreamingCompressedTiles) -> ValidatedTileStream {
    let mut wire = Vec::new();
    st.framed_write(&mut wire).unwrap();
    let mut parsed = None;
    CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
        parsed = Some(s);
        Ok(())
    })
    .unwrap();
    ValidatedTileStream::new(parsed.unwrap()).unwrap()
}

fn focus_only_hint(x: u32, y: u32) -> FrameHints {
    FrameHints {
        translation: Some(TranslationHint {
            focus_px: Some((x, y)),
            delta_px: None,
        }),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_copy_rects_2d_horizontal_diagonal_sidebar_multipane_drag_and_quad_hash_coherence() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();

    let (width, height, pad) = (1280usize, 768usize, 16usize);
    let stride = width * 4 + pad;
    let byte_len = height * stride;
    let (doc_w, doc_h) = (width + 400, height + 400);

    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format,
        };
        let doc_a = make_textured_doc(doc_w, doc_h, 0x1111_2222, has_alpha);
        let doc_b = make_textured_doc(doc_w, doc_h, 0x5555_6666, has_alpha);
        let doc_panel = make_textured_doc(doc_w, doc_h, 0xAAAA_BBBB, has_alpha);

        let decode_and_verify =
            |label: &str,
             prev_frame: &[u8],
             curr_frame: &[u8],
             hints: FrameHints,
             expected_deltas: &[(i64, i64)],
             comp: &mut ShardingCompressor,
             decomp: &mut ShardingDecompressor| {
                let (mut srv_scr, mut cli_scr, mut sh_scr) = (
                    ServerTileCache::new(),
                    ClientTileCache::new(),
                    ShadowBuffer::new(),
                );
                let (mut srv_pln, mut sh_pln) = (ServerTileCache::new(), ShadowBuffer::new());
                let mut canvas = vec![0xCDu8; byte_len];

                let mut apply_wire = |st: StreamingCompressedTiles,
                                      canvas: &mut [u8],
                                      cli: &mut ClientTileCache|
                 -> Vec<CopyRect> {
                    let val = roundtrip_tile_stream(st);
                    let crs = val.copy_rects().to_vec();
                    if !crs.is_empty() {
                        apply_copy_rects_in_place_parallel(canvas, stride, &crs, decomp);
                    }
                    decompress_and_unfilter_streaming(val, decomp, canvas, Some(cli)).unwrap();
                    crs
                };

                // Frame 0: full frame (seeds `ShadowQuadHashes`).
                let p0 = prev_frame.as_ptr();
                let bp0 = unsafe { BufferPointer::new(&p0, byte_len) };
                let mut st0 = None;
                filter_and_compress_full_streaming(
                    bp0,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    Some(&mut sh_scr),
                    Some(&mut srv_scr),
                    comp,
                    |s| st0 = Some(s),
                );
                filter_and_compress_full_streaming(
                    bp0,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    Some(&mut sh_pln),
                    Some(&mut srv_pln),
                    comp,
                    |_| {},
                );
                apply_wire(st0.unwrap(), &mut canvas, &mut cli_scr);
                assert_canvas_matches_frame(&canvas, prev_frame, meta, 0xCD);

                // Frame 1: 2D / multi-pane CopyRect commit.
                let p1 = curr_frame.as_ptr();
                let bp1 = unsafe { BufferPointer::new(&p1, byte_len) };
                let mut st1 = None;
                let res_scr = filter_and_compress_incremental_streaming_impl(
                    arch::Tier::detect(),
                    bp1,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh_scr,
                    Some(&mut srv_scr),
                    comp,
                    hints,
                    true,
                    |s| st1 = Some(s),
                );
                let res_pln = filter_and_compress_incremental_streaming_impl(
                    arch::Tier::detect(),
                    bp1,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh_pln,
                    Some(&mut srv_pln),
                    comp,
                    hints,
                    false,
                    |_| {},
                );
                assert_eq!(res_scr, res_pln, "{label} ({format:?}): screening mismatch");
                let crs = apply_wire(st1.unwrap(), &mut canvas, &mut cli_scr);
                assert_eq!(
                    crs, res_scr.copy_rects,
                    "{label} ({format:?}): wire mismatch"
                );
                for &(edx, edy) in expected_deltas {
                    assert!(
                        crs.iter().any(|cr| cr.dx() == edx && cr.dy() == edy),
                        "{label} ({format:?}): missing expected delta ({edx},{edy}) in {crs:?}"
                    );
                }
                assert_canvas_matches_frame(&canvas, curr_frame, meta, 0xCD);

                // Frame 2: unchanged frame MUST emit 0 wire bytes & `is_unchanged()`.
                let res_unch = filter_and_compress_incremental_streaming_impl(
                    arch::Tier::detect(),
                    bp1,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh_scr,
                    Some(&mut srv_scr),
                    comp,
                    FrameHints::default(),
                    true,
                    |_| panic!("{label} ({format:?}): unchanged frame emitted stream"),
                );
                assert!(
                    res_unch.is_unchanged(),
                    "{label} ({format:?}): expected unchanged"
                );

                // Frame 3: 1-px edit inside dst & outside dst proves `ShadowQuadHashes` coherence.
                let mut edited = curr_frame.to_vec();
                let first_cr = crs[0];
                let in_x = (first_cr.dst_x + first_cr.w / 2) as usize;
                let in_y = (first_cr.dst_y + first_cr.h / 2) as usize;
                edited[in_y * stride + in_x * 4] ^= 0x5A;
                edited[3 * stride + 5 * 4 + 1] ^= 0x3C;
                let p3 = edited.as_ptr();
                let bp3 = unsafe { BufferPointer::new(&p3, byte_len) };
                let mut st3 = None;
                let res3_scr = filter_and_compress_incremental_streaming_impl(
                    arch::Tier::detect(),
                    bp3,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh_scr,
                    Some(&mut srv_scr),
                    comp,
                    FrameHints::default(),
                    true,
                    |s| st3 = Some(s),
                );
                let res3_pln = filter_and_compress_incremental_streaming_impl(
                    arch::Tier::detect(),
                    bp3,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh_pln,
                    Some(&mut srv_pln),
                    comp,
                    FrameHints::default(),
                    false,
                    |_| {},
                );
                assert_eq!(
                    res3_scr, res3_pln,
                    "{label} ({format:?}): post-CopyRect edit screening mismatch"
                );
                apply_wire(st3.unwrap(), &mut canvas, &mut cli_scr);
                assert_canvas_matches_frame(&canvas, &edited, meta, 0xCD);
            };

        let no_hint = FrameHints::default();

        // 1. Pure horizontal scroll left (`dx = -96`) & right (`dx = +64`), 100% stateless.
        let mut f_prev = vec![0xCDu8; byte_len];
        let mut f_hleft = vec![0xCDu8; byte_len];
        let mut f_hright = vec![0xCDu8; byte_len];
        blit_doc_sub(
            &mut f_prev,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, height),
            (150, 100),
        );
        blit_doc_sub(
            &mut f_hleft,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, height),
            (246, 100),
        );
        blit_doc_sub(
            &mut f_hright,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, height),
            (86, 100),
        );
        decode_and_verify(
            "horiz_left",
            &f_prev,
            &f_hleft,
            no_hint,
            &[(-96, 0)],
            &mut comp,
            &mut decomp,
        );
        decode_and_verify(
            "horiz_right",
            &f_prev,
            &f_hright,
            no_hint,
            &[(64, 0)],
            &mut comp,
            &mut decomp,
        );

        // 2. Sidebar open (`dx = +280`) & close (`dx = -280`), 100% stateless.
        let mut f_sidebar = vec![0xCDu8; byte_len];
        blit_doc_sub(
            &mut f_sidebar,
            stride,
            &doc_b,
            doc_w,
            (0, 0),
            (280, height),
            (0, 0),
        );
        blit_doc_sub(
            &mut f_sidebar,
            stride,
            &doc_a,
            doc_w,
            (280, 0),
            (width - 280, height),
            (150, 100),
        );
        decode_and_verify(
            "sidebar_open",
            &f_prev,
            &f_sidebar,
            no_hint,
            &[(280, 0)],
            &mut comp,
            &mut decomp,
        );
        decode_and_verify(
            "sidebar_close",
            &f_sidebar,
            &f_prev,
            no_hint,
            &[(-280, 0)],
            &mut comp,
            &mut decomp,
        );

        // 3. 2D diagonal pan (`dx = -80, dy = -48` and `dx = +64, dy = +40`) with focus-only hint (no delta).
        let mut f_diag_ul = vec![0xCDu8; byte_len];
        let mut f_diag_dr = vec![0xCDu8; byte_len];
        blit_doc_sub(
            &mut f_diag_ul,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, height),
            (230, 148),
        );
        blit_doc_sub(
            &mut f_diag_dr,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, height),
            (86, 60),
        );
        let center_hint = focus_only_hint((width / 2) as u32, (height / 2) as u32);
        decode_and_verify(
            "diag_ul",
            &f_prev,
            &f_diag_ul,
            center_hint,
            &[(-80, -48)],
            &mut comp,
            &mut decomp,
        );
        decode_and_verify(
            "diag_dr",
            &f_prev,
            &f_diag_dr,
            center_hint,
            &[(64, 40)],
            &mut comp,
            &mut decomp,
        );

        // 4a. 2-pane split simultaneous vertical scroll, 100% stateless.
        let mut f_split_lr_prev = vec![0xCDu8; byte_len];
        let mut f_split_lr_curr = vec![0xCDu8; byte_len];
        blit_doc_sub(
            &mut f_split_lr_prev,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (620, height),
            (50, 100),
        );
        blit_doc_sub(
            &mut f_split_lr_prev,
            stride,
            &doc_b,
            doc_w,
            (660, 0),
            (620, height),
            (50, 100),
        );
        blit_doc_sub(
            &mut f_split_lr_curr,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (620, height),
            (50, 148),
        );
        blit_doc_sub(
            &mut f_split_lr_curr,
            stride,
            &doc_b,
            doc_w,
            (660, 0),
            (620, height),
            (50, 64),
        );
        decode_and_verify(
            "split_lr_vert",
            &f_split_lr_prev,
            &f_split_lr_curr,
            no_hint,
            &[(0, -48), (0, 36)],
            &mut comp,
            &mut decomp,
        );

        // 4b. 2-pane split top+bottom simultaneous vertical scroll, 100% stateless.
        let mut f_split_tb_prev = vec![0xCDu8; byte_len];
        let mut f_split_tb_curr = vec![0xCDu8; byte_len];
        blit_doc_sub(
            &mut f_split_tb_prev,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, 360),
            (50, 100),
        );
        blit_doc_sub(
            &mut f_split_tb_prev,
            stride,
            &doc_b,
            doc_w,
            (0, 400),
            (width, 368),
            (50, 100),
        );
        blit_doc_sub(
            &mut f_split_tb_curr,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (width, 360),
            (50, 136),
        );
        blit_doc_sub(
            &mut f_split_tb_curr,
            stride,
            &doc_b,
            doc_w,
            (0, 400),
            (width, 368),
            (50, 52),
        );
        decode_and_verify(
            "split_tb_vert",
            &f_split_tb_prev,
            &f_split_tb_curr,
            no_hint,
            &[(0, -36), (0, 48)],
            &mut comp,
            &mut decomp,
        );

        // 4c. 2-pane mixed: left vertical + right horizontal, 100% stateless.
        let mut f_split_vh_curr = f_split_lr_prev.clone();
        blit_doc_sub(
            &mut f_split_vh_curr,
            stride,
            &doc_a,
            doc_w,
            (0, 0),
            (620, height),
            (50, 148),
        );
        blit_doc_sub(
            &mut f_split_vh_curr,
            stride,
            &doc_b,
            doc_w,
            (660, 0),
            (620, height),
            (130, 100),
        );
        decode_and_verify(
            "split_vh_mixed",
            &f_split_lr_prev,
            &f_split_vh_curr,
            no_hint,
            &[(0, -48), (-80, 0)],
            &mut comp,
            &mut decomp,
        );

        // 5. Dragged floating panel (`420x320`): overlapping & disjoint with focus-only pointer hint.
        let mut f_drag_prev = f_prev.clone();
        blit_doc_sub(
            &mut f_drag_prev,
            stride,
            &doc_panel,
            doc_w,
            (80, 80),
            (420, 320),
            (0, 0),
        );
        let mut f_drag_ov = f_prev.clone();
        blit_doc_sub(
            &mut f_drag_ov,
            stride,
            &doc_panel,
            doc_w,
            (190, 160),
            (420, 320),
            (0, 0),
        );
        let mut f_drag_disj = f_prev.clone();
        blit_doc_sub(
            &mut f_drag_disj,
            stride,
            &doc_panel,
            doc_w,
            (680, 380),
            (420, 320),
            (0, 0),
        );
        decode_and_verify(
            "drag_overlap",
            &f_drag_prev,
            &f_drag_ov,
            focus_only_hint(400, 320),
            &[(110, 80)],
            &mut comp,
            &mut decomp,
        );
        decode_and_verify(
            "drag_disjoint",
            &f_drag_prev,
            &f_drag_disj,
            focus_only_hint(890, 540),
            &[(600, 300)],
            &mut comp,
            &mut decomp,
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_copy_rects_last_memory_smooth_and_advisory_translation_hint() {
    with_test_codec(|comp, decomp| {
        let (width, height) = (1024usize, 768usize);
        let stride = width * 4;
        let byte_len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        let (doc_w, doc_h) = (width + 400, height + 400);
        let doc = make_textured_doc(doc_w, doc_h, 0x2468_ACE0, false);
        let crop = |ox: usize, oy: usize| -> Vec<u8> {
            let mut out = vec![0u8; byte_len];
            blit_doc_sub(
                &mut out,
                stride,
                &doc,
                doc_w,
                (0, 0),
                (width, height),
                (ox, oy),
            );
            out
        };

        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; byte_len];
        let (mut ox, mut oy) = (200usize, 200usize);
        let f0 = crop(ox, oy);
        {
            let p = f0.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                None,
                comp,
                |s| st = Some(s),
            );
            decompress_and_unfilter_streaming(
                roundtrip_tile_stream(st.unwrap()),
                decomp,
                &mut canvas,
                None,
            )
            .unwrap();
        }

        // 1. Multi-frame smooth vertical & horizontal scroll, hinted diagonal pan,
        //    unhinted frame-2 diagonal inertia via `last_copy_rects`, and bogus-delta recovery.
        for &(dx, dy, hint) in &[
            (0i32, -24i32, FrameHints::default()),
            (0, -24, FrameHints::default()), // exact `last_copy_rects` hit
            (0, -30, FrameHints::default()), // smooth ±32px vertical probe hit
            (0, -18, FrameHints::default()), // smooth ±32px vertical probe hit
            (-24, 0, FrameHints::default()), // switches to horizontal
            (-24, 0, FrameHints::default()), // exact horizontal `last_copy_rects` hit
            (-16, 0, FrameHints::default()), // smooth ±32px horizontal probe hit
            (
                -36,
                -24,
                FrameHints {
                    translation: Some(TranslationHint {
                        focus_px: Some((512, 384)),
                        delta_px: Some((-36, -24)),
                    }),
                },
            ),
            // Unhinted frame-2 diagonal inertia: tracked statelessly via `last_copy_rects`!
            (-36, -24, FrameHints::default()),
            // Bogus/wrong-sign TranslationHint MUST still detect actual (28, 20) via Stage 3!
            (
                28,
                20,
                FrameHints {
                    translation: Some(TranslationHint {
                        focus_px: Some((99999, 99999)),
                        delta_px: Some((-17, 93)),
                    }),
                },
            ),
        ] {
            ox = (ox as isize - dx as isize) as usize;
            oy = (oy as isize - dy as isize) as usize;
            let next = crop(ox, oy);
            let p = next.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let mut st = None;
            let diff = filter_and_compress_incremental_streaming_with_hints(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                None,
                comp,
                hint,
                |s| st = Some(s),
            );
            assert_eq!(diff.copy_rects.len(), 1, "delta=({dx},{dy})");
            assert_eq!(
                (diff.copy_rects[0].dx(), diff.copy_rects[0].dy()),
                (i64::from(dx), i64::from(dy)),
                "delta=({dx},{dy})"
            );
            let val = roundtrip_tile_stream(st.unwrap());
            apply_copy_rects_in_place_parallel(&mut canvas, stride, val.copy_rects(), decomp);
            decompress_and_unfilter_streaming(val, decomp, &mut canvas, None).unwrap();
            assert_eq!(canvas, next, "pixel mismatch on delta=({dx},{dy})");
        }

        // 2. Bogus TranslationHint on static & typing frames MUST emit 0 CopyRects!
        let cur_frame = crop(ox, oy);
        let bogus = FrameHints {
            translation: Some(TranslationHint {
                focus_px: Some((400, 300)),
                delta_px: Some((-64, -32)),
            }),
        };
        {
            let p = cur_frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            assert!(detect_copy_rects_with_hints(bp, &cur_frame, meta, None, bogus).is_empty());
        }
        let mut typed = cur_frame;
        for y in 200..220 {
            for x in 200..360 {
                typed[y * stride + x * 4] ^= 0x5A;
            }
        }
        {
            let p = typed.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let mut st = None;
            let diff = filter_and_compress_incremental_streaming_with_hints(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                None,
                comp,
                bogus,
                |s| st = Some(s),
            );
            assert!(diff.copy_rects.is_empty(), "bogus hint caused FP on typing");
            decompress_and_unfilter_streaming(
                roundtrip_tile_stream(st.unwrap()),
                decomp,
                &mut canvas,
                None,
            )
            .unwrap();
            assert_eq!(canvas, typed);
        }

        // 3. Multi-frame floating-panel drag: frame 1 focus-only hint, frames 2..5
        //    unhinted MUST advance `(dst_x, dst_y)` every frame (never stick to prior pos).
        let bg = crop(100, 100);
        let panel = make_textured_doc(320, 260, 0x7777_8888, false);
        let make_drag = |px: usize, py: usize| -> Vec<u8> {
            let mut f = bg.clone();
            blit_doc_sub(&mut f, stride, &panel, 320, (px, py), (320, 260), (0, 0));
            f
        };
        let drag0 = make_drag(80, 60);
        {
            let p = drag0.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                None,
                comp,
                |s| st = Some(s),
            );
            decompress_and_unfilter_streaming(
                roundtrip_tile_stream(st.unwrap()),
                decomp,
                &mut canvas,
                None,
            )
            .unwrap();
        }
        for k in 1..=5usize {
            let (px, py) = (80 + k * 48, 60 + k * 32);
            let next = make_drag(px, py);
            let p = next.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let hint = if k == 1 {
                focus_only_hint((px + 160) as u32, (py + 130) as u32)
            } else {
                FrameHints::default()
            };
            let mut st = None;
            let diff = filter_and_compress_incremental_streaming_with_hints(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                None,
                comp,
                hint,
                |s| st = Some(s),
            );
            assert_eq!(diff.copy_rects.len(), 1, "drag step k={k}");
            let cr = diff.copy_rects[0];
            assert_eq!((cr.dx(), cr.dy()), (48, 32), "drag delta k={k}");
            assert!(
                cr.dst_x.abs_diff(px as u32) <= 4 && cr.dst_y.abs_diff(py as u32) <= 4,
                "drag k={k}: stuck at stale dst ({},{}) instead of ({px},{py})",
                cr.dst_x,
                cr.dst_y
            );
            let val = roundtrip_tile_stream(st.unwrap());
            apply_copy_rects_in_place_parallel(&mut canvas, stride, val.copy_rects(), decomp);
            decompress_and_unfilter_streaming(val, decomp, &mut canvas, None).unwrap();
            assert_eq!(canvas, next, "drag pixel mismatch k={k}");
        }
    });
}

#[test]
fn test_copy_rects_2d_zero_false_positives_and_miri_safe_blits() {
    // 1. Miri-safe in-place 2D CopyRect blit tests (horizontal same-row
    //    overlapping both signs, diagonal overlapping all 4 quadrants,
    //    disjoint drag, multi-pane list, padded stride).
    let w = if cfg!(miri) { 64usize } else { 256usize };
    let h = if cfg!(miri) { 48usize } else { 192usize };
    let stride = w * 4 + 12;
    let base: Vec<u8> = (0..h * stride)
        .map(|i| ((i * 29 + (i >> 5) * 13 + 7) & 0xFF) as u8)
        .collect();
    let ref_apply = |buf: &mut [u8], cr: CopyRect| {
        let snap = buf.to_vec();
        for r in 0..cr.h as usize {
            let s = (cr.src_y as usize + r) * stride + cr.src_x as usize * 4;
            let d = (cr.dst_y as usize + r) * stride + cr.dst_x as usize * 4;
            let n = cr.w as usize * 4;
            buf[d..d + n].copy_from_slice(&snap[s..s + n]);
        }
    };
    let cases = [
        CopyRect {
            src_x: 12,
            src_y: 4,
            dst_x: 4,
            dst_y: 4,
            w: 36,
            h: 24,
        },
        CopyRect {
            src_x: 4,
            src_y: 4,
            dst_x: 15,
            dst_y: 4,
            w: 36,
            h: 24,
        },
        CopyRect {
            src_x: 10,
            src_y: 12,
            dst_x: 3,
            dst_y: 5,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 3,
            src_y: 5,
            dst_x: 11,
            dst_y: 13,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 12,
            src_y: 4,
            dst_x: 4,
            dst_y: 12,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 4,
            src_y: 12,
            dst_x: 12,
            dst_y: 4,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 2,
            src_y: 2,
            dst_x: 34,
            dst_y: 22,
            w: 20,
            h: 18,
        },
    ];
    for cr in cases {
        let mut got = base.clone();
        let mut exp = base.clone();
        apply_copy_rect_in_place(&mut got, stride, cr);
        ref_apply(&mut exp, cr);
        assert_eq!(got, exp, "in-place 2D CopyRect mismatch for {cr:?}");
    }

    #[cfg(not(miri))]
    {
        // 2. Zero false positives (both stateless and with focus-only hint) on
        //    solid popup, checkerboard flip, stripe recolor, and unrelated photo switch.
        let (width, height) = (768usize, 512usize);
        let st = width * 4;
        let len = height * st;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: st as i32,
            format: BufferFormat::Xrgb8888,
        };
        let solid_a = [20u8, 30, 40, 0xFF].repeat(width * height);
        let mut solid_popup = solid_a.clone();
        for y in 60..420 {
            for x in 100..640 {
                solid_popup[y * st + x * 4..y * st + x * 4 + 4]
                    .copy_from_slice(&[200, 180, 160, 0xFF]);
            }
        }
        let (mut checker_a, mut checker_b) = (vec![0u8; len], vec![0u8; len]);
        for y in 0..height {
            for x in 0..width {
                let o = y * st + x * 4;
                let even = ((x / 8) ^ (y / 8)) & 1 == 0;
                let (a, b) = if even { (240, 20) } else { (20, 240) };
                checker_a[o..o + 4].copy_from_slice(&[a, a, a, 0xFF]);
                checker_b[o..o + 4].copy_from_slice(&[b, b, b, 0xFF]);
            }
        }
        let (mut stripes_a, mut stripes_b) = (vec![0u8; len], vec![0u8; len]);
        for y in 0..height {
            let ca = if (y / 4) & 1 == 0 {
                [250, 250, 250, 0xFF]
            } else {
                [30, 30, 30, 0xFF]
            };
            let cb = if (y / 4) & 1 == 0 {
                [40, 60, 220, 0xFF]
            } else {
                [220, 180, 40, 0xFF]
            };
            for x in 0..width {
                let o = y * st + x * 4;
                stripes_a[o..o + 4].copy_from_slice(&ca);
                stripes_b[o..o + 4].copy_from_slice(&cb);
            }
        }
        let (mut photo_a, mut photo_b) = (vec![0u8; len], vec![0u8; len]);
        fill_smooth_photo(
            &mut photo_a,
            width,
            TileRect {
                x: 0,
                y: 0,
                w: width as u32,
                h: height as u32,
            },
            0xFF,
        );
        for y in 0..height {
            for x in 0..width {
                let o = y * st + x * 4;
                photo_b[o] = ((x * 3 + y * 5) & 0xFF) as u8;
                photo_b[o + 1] = ((x * 7 + y * 2 + 120) & 0xFF) as u8;
                photo_b[o + 2] = (255 - ((x + y) & 0xFF)) as u8;
                photo_b[o + 3] = 0xFF;
            }
        }
        let hint_mid = focus_only_hint(384, 256);
        for (name, prev, curr) in [
            ("solid_popup", &solid_a, &solid_popup),
            ("checker_flip", &checker_a, &checker_b),
            ("stripes_recolor", &stripes_a, &stripes_b),
            ("photo_switch", &photo_a, &photo_b),
        ] {
            let p = curr.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            for hints in [FrameHints::default(), hint_mid] {
                let got = detect_copy_rects_with_hints(bp, prev, meta, None, hints);
                assert!(
                    got.is_empty(),
                    "FP CopyRect on {name} (hints={hints:?}): {got:?}"
                );
            }
        }

        // 3. Cross-tier SIMD parity on stateless horizontal & focus-hinted diagonal detection.
        let tiers = arch::Tier::supported_tiers();
        let doc = make_textured_doc(width + 200, height + 200, 0xCAFE_1234, false);
        let crop = |ox: usize, oy: usize| -> Vec<u8> {
            let mut out = vec![0u8; len];
            blit_doc_sub(
                &mut out,
                st,
                &doc,
                width + 200,
                (0, 0),
                (width, height),
                (ox, oy),
            );
            out
        };
        let (f0, f_h, f_d) = (crop(80, 80), crop(160, 80), crop(140, 128));
        for (name, curr, hints, expected) in [
            ("horiz", &f_h, FrameHints::default(), (-80, 0)),
            ("diag", &f_d, hint_mid, (-60, -48)),
        ] {
            let p = curr.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let base_res =
                scroll::detect_copy_rects_with_tier(bp, &f0, meta, None, hints, tiers[0]);
            assert_eq!(base_res.len(), 1, "{name}: expected 1 CopyRect");
            assert_eq!((base_res[0].dx(), base_res[0].dy()), expected, "{name}");
            for &tier in &tiers[1..] {
                let got = scroll::detect_copy_rects_with_tier(bp, &f0, meta, None, hints, tier);
                assert_eq!(got, base_res, "tier={tier:?} mismatch on {name}");
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn smooth_scroll_sparse_page_rejects_stale_delta() {
    // Mostly-white document (~85% solid background, narrow text column)
    // scrolling with varying smooth deltas (-8, -10, -12, -8): Fast-path 0a
    // must never accept the prior frame's stale delta when actual dy changes.
    let (width, height, tall_h) = (1024usize, 512usize, 700usize);
    let stride = width * 4;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut tall = vec![0xFFu8; tall_h * stride];
    for y in 0..tall_h {
        if (y % 18) < 6 {
            for x in 180..500 {
                let h = (x as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let m = h ^ (h >> 29);
                if (m & 7) < 3 {
                    let o = y * stride + x * 4;
                    let shade = 0x18u8.wrapping_add(((m >> 8) & 0x3F) as u8);
                    tall[o] = shade;
                    tall[o + 1] = shade.wrapping_add(((m >> 16) & 0x0F) as u8);
                    tall[o + 2] = shade.wrapping_add(((m >> 20) & 0x0F) as u8);
                    tall[o + 3] = 0xFF;
                }
            }
        }
    }
    let crop = |y0: usize| -> Vec<u8> { tall[y0 * stride..(y0 + height) * stride].to_vec() };
    let f0 = crop(0);
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let (mut shadow, mut srv, mut cli) = (
        ShadowBuffer::new(),
        ServerTileCache::new(),
        ClientTileCache::new(),
    );
    let mut canvas = vec![0u8; height * stride];

    let p0 = f0.as_ptr();
    let bp0 = unsafe { BufferPointer::new(&p0, f0.len()) };
    let mut s0 = None;
    filter_and_compress_full_streaming(
        bp0,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        CompressionMode::Lossless,
        Some(&mut shadow),
        Some(&mut srv),
        &mut comp,
        |s| s0 = Some(s),
    );
    decompress_and_unfilter_streaming(
        roundtrip_tile_stream(s0.unwrap()),
        &mut decomp,
        &mut canvas,
        Some(&mut cli),
    )
    .unwrap();
    assert_eq!(canvas, f0);

    let mut cur_y = 0usize;
    for (step_idx, delta) in [8usize, 10, 12, 8].into_iter().enumerate() {
        cur_y += delta;
        let f = crop(cur_y);
        let p = f.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, f.len()) };
        let mut st = None;
        let res = filter_and_compress_incremental_streaming(
            bp,
            ClientId(1),
            WlSurfaceId(1),
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp,
            |s| st = Some(s),
        );
        assert_eq!(res.copy_rects.len(), 1, "step={step_idx} delta={delta}");
        assert_eq!(
            res.copy_rects[0].dy(),
            -(delta as i64),
            "delta={delta}: accepted stale dy {:?}",
            res.copy_rects[0]
        );
        assert!(
            res.dirty_tiles.len() <= 8,
            "delta={delta}: too many dirty tiles"
        );
        let val = roundtrip_tile_stream(st.unwrap());
        apply_copy_rects_in_place_parallel(&mut canvas, stride, val.copy_rects(), &mut decomp);
        decompress_and_unfilter_streaming(val, &mut decomp, &mut canvas, Some(&mut cli)).unwrap();
        assert_eq!(canvas, f, "delta={delta}: decoded mismatch");
        assert_eq!(
            shadow.as_slice(),
            f.as_slice(),
            "delta={delta}: shadow mismatch"
        );
    }
}

#[cfg(not(miri))]
#[test]
fn apply_copy_rect_parallel_diagonal_overlap_parity() {
    // Exercises seam-saved parallel diagonal overlap across all 4 sign
    // quadrants (dx < 0 / > 0) x (dy < 0 / > 0) and both temporal & NT-stream
    // modes (> PARALLEL_SCROLL_MIN_BYTES = 512 KiB).
    let width = 768usize;
    let height = 384usize;
    let stride = width * 4;
    let len = height * stride;
    let mut init = vec![0u8; len];
    for y in 0..height {
        for x in 0..width {
            let o = y * stride + x * 4;
            init[o] = ((x.wrapping_mul(37) ^ y.wrapping_mul(13)) & 0xFF) as u8;
            init[o + 1] = ((x.wrapping_add(y.wrapping_mul(7))) & 0xFF) as u8;
            init[o + 2] = ((x.wrapping_mul(11).wrapping_add(y.wrapping_mul(29))) & 0xFF) as u8;
            init[o + 3] = 0xFF;
        }
    }
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();
    let tiers = arch::Tier::supported_tiers();
    let cases = [
        // (src_x, src_y, dst_x, dst_y, w, h) covering all 4 diagonal directions.
        CopyRect {
            src_x: 48,
            src_y: 28,
            dst_x: 16,
            dst_y: 8,
            w: 688,
            h: 332,
        },
        CopyRect {
            src_x: 16,
            src_y: 28,
            dst_x: 52,
            dst_y: 8,
            w: 688,
            h: 332,
        },
        CopyRect {
            src_x: 48,
            src_y: 8,
            dst_x: 16,
            dst_y: 32,
            w: 688,
            h: 332,
        },
        CopyRect {
            src_x: 16,
            src_y: 8,
            dst_x: 52,
            dst_y: 32,
            w: 688,
            h: 332,
        },
        // Small shift_y (8 bands) and larger shift_y (2-3 bands).
        CopyRect {
            src_x: 24,
            src_y: 12,
            dst_x: 8,
            dst_y: 4,
            w: 720,
            h: 360,
        },
        CopyRect {
            src_x: 8,
            src_y: 4,
            dst_x: 24,
            dst_y: 12,
            w: 720,
            h: 360,
        },
    ];
    for cr in cases {
        let mut expected = init.clone();
        apply_copy_rect_in_place(&mut expected, stride, cr);
        for &tier in &tiers {
            for use_stream in [false, true] {
                let mut got = init.clone();
                scroll::apply_copy_rect_in_place_parallel_with(
                    &mut got,
                    stride,
                    cr,
                    &mut decomp,
                    tier,
                    use_stream,
                );
                assert_eq!(
                    got, expected,
                    "parallel diagonal mismatch cr={cr:?} tier={tier:?} stream={use_stream}"
                );
            }
        }
    }
}

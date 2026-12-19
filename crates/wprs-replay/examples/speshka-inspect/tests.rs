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

use std::collections::HashSet;
use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::io::BufWriter;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use png::BitDepth;
use png::ColorType;
use png::Decoder;
use png::Encoder;
use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
use wprs_protocol::args::CompressionKind;
use wprs_protocol::args::JpegQuality;
use wprs_protocol::args::TileCacheL2MiB;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::framing::AlphaChannel;
use wprs_protocol::serialization::framing::CacheHitRef;
use wprs_protocol::serialization::framing::CacheHitRegion;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::CopyRect;
use wprs_protocol::serialization::framing::EncodedBytes;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::LeafPayload;
use wprs_protocol::serialization::framing::RawBufferHeader;
use wprs_protocol::serialization::framing::SubTile;
use wprs_protocol::serialization::framing::TileCacheConfig;
use wprs_protocol::serialization::framing::TilePayload;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::WireTraceHeader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_protocol::wire_trace::WireTraceWriter;

use super::COPY_RECT_OUTLINE_RGB;
use super::InspectArgs;
use super::InspectReport;
use super::OutputSlot;
use super::OverlaySpan;
use super::TileMode;
use super::TileModeMetrics;
use super::analyze_tile_frame;
use super::classify_palette_bpp;
use super::compute_quality_metrics;
use super::median_ms;
use super::overlay_tint_rgb;
use super::parse_cli_args_from;
use super::render_error_diff_rgba;
use super::render_overlay_rgba;
use super::run_inspect;
use super::sanitize_stem;

#[test]
fn cli_parsing_all_flags_and_validation() {
    let default_args = parse_cli_args_from(["frame.png"]).unwrap();
    assert_eq!(
        default_args,
        InspectArgs {
            mode: CompressionKind::Lossless,
            quality: JpegQuality::default(),
            subsamp: JpegSubsamp::Sub444,
            tile_cache_l2_mib: None,
            sequence: false,
            threads: None,
            iterations: 1,
            overlay_out: None,
            diff_out: None,
            json: false,
            inputs: vec![PathBuf::from("frame.png")],
        },
    );

    let full_args = parse_cli_args_from([
        "--mode",
        "hybrid",
        "--quality",
        "85",
        "--subsamp",
        "420",
        "--tile-cache-l2-mib",
        "32",
        "--sequence",
        "--threads",
        "4",
        "--iterations",
        "3",
        "--overlay-out",
        "/tmp/ov.png",
        "--diff-out",
        "/tmp/diffs",
        "--json",
        "a.png",
        "b.png",
    ])
    .unwrap();
    assert_eq!(
        full_args,
        InspectArgs {
            mode: CompressionKind::Hybrid,
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
            tile_cache_l2_mib: Some(TileCacheL2MiB::new(32).unwrap()),
            sequence: true,
            threads: Some(4),
            iterations: 3,
            overlay_out: Some(PathBuf::from("/tmp/ov.png")),
            diff_out: Some(PathBuf::from("/tmp/diffs")),
            json: true,
            inputs: vec![PathBuf::from("a.png"), PathBuf::from("b.png")],
        },
    );

    let sub422 = parse_cli_args_from([
        "--subsamp",
        "422",
        "--tile-cache-l2-mib",
        "0",
        "trace.wprst",
    ])
    .unwrap();
    assert_eq!(sub422.subsamp, JpegSubsamp::Sub422);
    assert_eq!(
        sub422.tile_cache_l2_mib,
        Some(TileCacheL2MiB::new(0).unwrap())
    );

    // Invalid inputs and flags must fail cleanly.
    assert!(parse_cli_args_from::<[&str; 0], &str>([]).is_err());
    assert!(parse_cli_args_from(["--mode", "invalid", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--quality", "0", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--quality", "101", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--subsamp", "411", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--threads", "0", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--iterations", "0", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--tile-cache-l2-mib", "2048", "a.png"]).is_err());
    assert!(parse_cli_args_from(["--unknown-flag", "a.png"]).is_err());
}

#[test]
fn palette_bpp_classification_and_tile_frame_breakdown() {
    for (has_alpha, stride) in [(false, 3usize), (true, 4usize)] {
        assert_eq!(
            classify_palette_bpp(has_alpha, 2 * stride),
            TileMode::Palette1bpp
        );
        assert_eq!(
            classify_palette_bpp(has_alpha, 3 * stride),
            TileMode::Palette2bpp
        );
        assert_eq!(
            classify_palette_bpp(has_alpha, 4 * stride),
            TileMode::Palette2bpp
        );
        assert_eq!(
            classify_palette_bpp(has_alpha, 5 * stride),
            TileMode::Palette4bpp
        );
        assert_eq!(
            classify_palette_bpp(has_alpha, 16 * stride),
            TileMode::Palette4bpp
        );
        assert_eq!(
            classify_palette_bpp(has_alpha, 17 * stride),
            TileMode::Palette8bpp
        );
        assert_eq!(
            classify_palette_bpp(has_alpha, 256 * stride),
            TileMode::Palette8bpp
        );
    }

    let make_rect = |i: u32| TileRect {
        x: i * 16,
        y: 0,
        w: 16,
        h: 16,
    };
    let tile_rects: Vec<TileRect> = (0..12).map(make_rect).collect();
    let copy_rects = vec![
        CopyRect {
            src_x: 0,
            src_y: 16,
            dst_x: 0,
            dst_y: 0,
            w: 32,
            h: 16,
        },
        CopyRect {
            src_x: 32,
            src_y: 16,
            dst_x: 32,
            dst_y: 0,
            w: 32,
            h: 16,
        },
    ];
    let header = RawBufferHeader {
        frame_seq: 0,
        client: 1,
        surface: 2,
        metadata: BufferMetadata {
            width: 256,
            height: 64,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        },
        incremental: true,
        copy_rects,
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects,
    };

    let t_solid = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    };
    let t_pal1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![0u8; 2 * 3],
            data: EncodedBytes::Uncompressed(vec![0u8; 32]),
        }),
    };
    let t_pal2 = CompressedTile {
        tile_idx: 2,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: true,
            palette: vec![0u8; 4 * 4],
            data: EncodedBytes::Zstd(vec![1u8; 20]),
        }),
    };
    let t_pal4 = CompressedTile {
        tile_idx: 3,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![0u8; 12 * 3],
            data: EncodedBytes::Zstd(vec![2u8; 40]),
        }),
    };
    let t_pal8 = CompressedTile {
        tile_idx: 4,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![0u8; 64 * 3],
            data: EncodedBytes::Zstd(vec![3u8; 80]),
        }),
    };
    let t_aos = CompressedTile {
        tile_idx: 5,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::AosZstd {
            predictors: vec![0u8; 4],
            color: EncodedBytes::Zstd(vec![4u8; 100]),
            alpha: AlphaChannel::Constant(0x80),
        }),
    };
    let t_jpeg = CompressedTile {
        tile_idx: 6,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Jpeg {
            quality: JpegQuality::new(90).unwrap(),
            data: vec![5u8; 120],
            alpha: AlphaChannel::Omitted,
        }),
    };
    let t_hit = CompressedTile {
        tile_idx: 7,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 42,
            region: CacheHitRegion::Full,
        }),
    };
    let t_brep = CompressedTile {
        tile_idx: 8,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::BandRepRow {
            dict_id: 0,
            is_rep: vec![0xFE, 0xFF],
            fallback_bg: None,
            color: EncodedBytes::Uncompressed(vec![0u8; 16 * 3]),
            alpha: AlphaChannel::Omitted,
        }),
    };
    let t_bdict = CompressedTile {
        tile_idx: 9,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::BandRepRow {
            dict_id: 5,
            is_rep: vec![0xFE, 0xFF],
            fallback_bg: Some([10, 20, 30]),
            color: EncodedBytes::Zstd(vec![7u8; 24]),
            alpha: AlphaChannel::Omitted,
        }),
    };
    let t_rans = CompressedTile {
        tile_idx: 10,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::StripRans {
            data: vec![9u8; 64],
            alpha: AlphaChannel::Constant(0xFF),
        }),
    };

    let sub0_rect = TileRect {
        x: 176,
        y: 0,
        w: 8,
        h: 8,
    };
    let sub1_rect = TileRect {
        x: 184,
        y: 0,
        w: 8,
        h: 8,
    };
    let sub2_rect = TileRect {
        x: 176,
        y: 8,
        w: 8,
        h: 8,
    };
    let sub3_rect = TileRect {
        x: 184,
        y: 8,
        w: 8,
        h: 8,
    };
    let sub_solid_payload = LeafPayload::Solid([1, 2, 3, 0x80]);
    let sub_pal2_payload = LeafPayload::Palette {
        has_alpha: false,
        palette: vec![0u8; 3 * 3],
        data: EncodedBytes::Uncompressed(vec![0u8; 16]),
    };
    let sub_aos_payload = LeafPayload::AosZstd {
        predictors: vec![0u8; 2],
        color: EncodedBytes::Uncompressed(vec![0u8; 50]),
        alpha: AlphaChannel::Omitted,
    };
    let sub_jpeg_payload = LeafPayload::Jpeg {
        quality: JpegQuality::new(85).unwrap(),
        data: vec![0u8; 60],
        alpha: AlphaChannel::Omitted,
    };
    let t_split = CompressedTile {
        tile_idx: 11,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: sub0_rect,
                payload: sub_solid_payload.clone(),
            },
            SubTile {
                rect: sub1_rect,
                payload: sub_pal2_payload.clone(),
            },
            SubTile {
                rect: sub2_rect,
                payload: sub_aos_payload.clone(),
            },
            SubTile {
                rect: sub3_rect,
                payload: sub_jpeg_payload.clone(),
            },
        ]),
    };

    let tiles = vec![
        t_solid.clone(),
        t_pal1.clone(),
        t_pal2.clone(),
        t_pal4.clone(),
        t_pal8.clone(),
        t_aos.clone(),
        t_jpeg.clone(),
        t_hit.clone(),
        t_brep.clone(),
        t_bdict.clone(),
        t_rans.clone(),
        t_split,
    ];

    let (counts, wire, spans) = analyze_tile_frame(&header, &tiles, true);
    assert_eq!(
        counts,
        TileModeMetrics {
            solid: 2,
            palette_1bpp: 1,
            palette_2bpp: 2,
            palette_4bpp: 1,
            palette_8bpp: 1,
            aos_zstd: 2,
            band_reprow: 1,
            band_reprow_dict: 1,
            strip_rans: 1,
            jpeg: 2,
            cache_hit: 1,
            copy_rect: 2,
        },
    );

    let sub_prefix = wprs_protocol::serialization::framing::SUBTILE_RECT_WIRE_LEN as u64 + 1;
    assert_eq!(
        wire.solid,
        filtering::tile_wire_bytes(&t_solid)
            + sub_prefix
            + filtering::leaf_payload_wire_body_bytes(&sub_solid_payload),
    );
    assert_eq!(wire.palette_1bpp, filtering::tile_wire_bytes(&t_pal1));
    assert_eq!(
        wire.palette_2bpp,
        filtering::tile_wire_bytes(&t_pal2)
            + sub_prefix
            + filtering::leaf_payload_wire_body_bytes(&sub_pal2_payload),
    );
    assert_eq!(wire.palette_4bpp, filtering::tile_wire_bytes(&t_pal4));
    assert_eq!(wire.palette_8bpp, filtering::tile_wire_bytes(&t_pal8));
    assert_eq!(
        wire.aos_zstd,
        filtering::tile_wire_bytes(&t_aos)
            + sub_prefix
            + filtering::leaf_payload_wire_body_bytes(&sub_aos_payload),
    );
    assert_eq!(wire.band_reprow, filtering::tile_wire_bytes(&t_brep));
    assert_eq!(wire.band_reprow_dict, filtering::tile_wire_bytes(&t_bdict));
    assert_eq!(wire.strip_rans, filtering::tile_wire_bytes(&t_rans));
    assert_eq!(
        wire.jpeg,
        filtering::tile_wire_bytes(&t_jpeg)
            + sub_prefix
            + filtering::leaf_payload_wire_body_bytes(&sub_jpeg_payload),
    );
    assert_eq!(wire.cache_hit, filtering::tile_wire_bytes(&t_hit));
    assert_eq!(wire.copy_rect, 2 * 24);

    // 11 leaf/hit tiles + 4 split sub-tiles = 15 overlay spans.
    assert_eq!(spans.len(), 15);
    assert_eq!(
        &spans[8..11],
        &[
            OverlaySpan {
                rect: make_rect(8),
                mode: TileMode::BandRepRow,
            },
            OverlaySpan {
                rect: make_rect(9),
                mode: TileMode::BandRepRowDict,
            },
            OverlaySpan {
                rect: make_rect(10),
                mode: TileMode::StripRans,
            },
        ],
    );
    assert_eq!(
        &spans[11..],
        &[
            OverlaySpan {
                rect: sub0_rect,
                mode: TileMode::Solid,
            },
            OverlaySpan {
                rect: sub1_rect,
                mode: TileMode::Palette2bpp,
            },
            OverlaySpan {
                rect: sub2_rect,
                mode: TileMode::AosZstd,
            },
            OverlaySpan {
                rect: sub3_rect,
                mode: TileMode::Jpeg,
            },
        ],
    );
}

#[test]
fn quality_metrics_exact_known_delta_alpha_and_tiny() {
    let w = 16usize;
    let h = 16usize;
    let stride = w * 4;
    let mut src = vec![0u8; h * stride];
    for y in 0..h {
        for x in 0..w {
            let off = y * stride + x * 4;
            src[off] = (x * 15) as u8;
            src[off + 1] = (y * 15) as u8;
            src[off + 2] = ((x + y) * 7) as u8;
            src[off + 3] = 0xFF;
        }
    }

    // 1. Exact match -> PSNR = inf (None), SSIM = 1.0, MaxE = 0.
    let q_exact = compute_quality_metrics(&src, stride, &src, stride, w, h, BufferFormat::Xrgb8888);
    assert_eq!(q_exact.psnr_db, None);
    assert_eq!(q_exact.ssim, 1.0);
    assert_eq!(q_exact.max_error, 0);

    // 2. Alpha-only delta: ignored for Xrgb8888, captured in MaxE for Argb8888.
    let mut alpha_delta = src.clone();
    alpha_delta[3] = 0xF8; // |255 - 248| = 7
    let q_xrgb = compute_quality_metrics(
        &src,
        stride,
        &alpha_delta,
        stride,
        w,
        h,
        BufferFormat::Xrgb8888,
    );
    assert_eq!(q_xrgb.psnr_db, None);
    assert_eq!(q_xrgb.ssim, 1.0);
    assert_eq!(q_xrgb.max_error, 0);

    let q_argb = compute_quality_metrics(
        &src,
        stride,
        &alpha_delta,
        stride,
        w,
        h,
        BufferFormat::Argb8888,
    );
    assert_eq!(q_argb.psnr_db, None);
    assert_eq!(q_argb.ssim, 1.0);
    assert_eq!(q_argb.max_error, 7);

    // 3. Known RGB delta (+10 on R channel of every pixel) -> exact PSNR & MaxE.
    let mut r_shifted = src.clone();
    for px in r_shifted.as_chunks_mut::<4>().0 {
        px[2] = px[2].saturating_add(10);
    }
    let q_delta = compute_quality_metrics(
        &src,
        stride,
        &r_shifted,
        stride,
        w,
        h,
        BufferFormat::Xrgb8888,
    );
    assert_eq!(q_delta.max_error, 10);
    let expected_mse = 100.0f64 / 3.0;
    let expected_psnr = 10.0 * ((255.0 * 255.0) / expected_mse).log10();
    let psnr = q_delta
        .psnr_db
        .expect("non-zero delta must have finite PSNR");
    assert!((psnr - expected_psnr).abs() < 1e-6);
    assert!(q_delta.ssim.is_finite() && q_delta.ssim > 0.0 && q_delta.ssim < 1.0);

    // 4. Sub-8x8 tiny image must produce finite non-NaN PSNR and SSIM.
    let tw = 4usize;
    let th = 3usize;
    let t_stride = tw * 4;
    let tiny_src = vec![100u8; th * t_stride];
    let mut tiny_dst = tiny_src.clone();
    tiny_dst[2] = 112; // R delta = 12
    let q_tiny = compute_quality_metrics(
        &tiny_src,
        t_stride,
        &tiny_dst,
        t_stride,
        tw,
        th,
        BufferFormat::Xrgb8888,
    );
    assert_eq!(q_tiny.max_error, 12);
    assert!(q_tiny.psnr_db.is_some_and(f64::is_finite));
    assert!(q_tiny.ssim.is_finite() && !q_tiny.ssim.is_nan() && q_tiny.ssim <= 1.0);

    // 5. Empty 0x0 image.
    let q_empty = compute_quality_metrics(&[], 0, &[], 0, 0, 0, BufferFormat::Xrgb8888);
    assert_eq!(q_empty.psnr_db, None);
    assert_eq!(q_empty.ssim, 1.0);
    assert_eq!(q_empty.max_error, 0);
}

#[test]
fn overlay_renderer_distinct_colors_borders_copy_rect_and_dimming() {
    let modes = [
        TileMode::Solid,
        TileMode::Palette1bpp,
        TileMode::Palette2bpp,
        TileMode::Palette4bpp,
        TileMode::Palette8bpp,
        TileMode::AosZstd,
        TileMode::BandRepRow,
        TileMode::BandRepRowDict,
        TileMode::StripRans,
        TileMode::Jpeg,
        TileMode::CacheHit,
    ];
    let mut palette_set = HashSet::new();
    for mode in modes {
        assert!(
            palette_set.insert(overlay_tint_rgb(mode)),
            "Duplicate tint color for {mode:?}.",
        );
    }
    assert!(
        palette_set.insert(COPY_RECT_OUTLINE_RGB),
        "CopyRect outline color collided with a TileMode tint.",
    );

    // Canvas: 104x24 uniform gray BGRA `[120, 120, 120, 255]`.
    // Row 0..8: 11 tiles of 8x8 (one per TileMode) at x = 0..88; unchanged at x = 88..104.
    // Row 10..20: CopyRect 12x10 at x = 4..16.
    let w = 104usize;
    let h = 24usize;
    let stride = w * 4;
    let mut bgra = vec![0u8; h * stride];
    for px in bgra.as_chunks_mut::<4>().0 {
        *px = [120, 120, 120, 0xFF];
    }

    let mut spans: Vec<OverlaySpan> = modes
        .iter()
        .enumerate()
        .map(|(i, &mode)| OverlaySpan {
            rect: TileRect {
                x: (i * 8) as u32,
                y: 0,
                w: 8,
                h: 8,
            },
            mode,
        })
        .collect();
    // Include an out-of-bounds overflowing span to verify safe clipping.
    spans.push(OverlaySpan {
        rect: TileRect {
            x: u32::MAX,
            y: 0,
            w: u32::MAX,
            h: 8,
        },
        mode: TileMode::Solid,
    });

    let copy_rects = [CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 4,
        dst_y: 10,
        w: 12,
        h: 10,
    }];

    let rgba = render_overlay_rgba(
        &bgra,
        stride,
        w,
        h,
        BufferFormat::Xrgb8888,
        &spans,
        &copy_rects,
    );
    assert_eq!(rgba.len(), w * h * 4);

    let px_at = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * w + x) * 4;
        [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
    };

    // Unchanged pixel dimmed to `(120 * 140 + 127) / 255 = 66`.
    assert_eq!(px_at(96, 4), [66, 66, 66, 0xFF]);

    // All 11 mode interiors are pairwise distinct and differ from their 1-px border.
    let mut interior_colors = HashSet::new();
    for i in 0..modes.len() {
        let interior = px_at(i * 8 + 3, 3);
        let border = px_at(i * 8, 0);
        assert_eq!(interior[3], 0xFF);
        assert_eq!(border[3], 0xFF);
        assert_ne!(
            interior, border,
            "Tile border must differ from fill for mode index {i}"
        );
        assert!(
            interior_colors.insert(interior),
            "Interior color collision at mode index {i}",
        );
    }

    // CopyRect: 2-px aqua border on rows 10..12 and cols 4..6, un-dimmed interior at (8, 15).
    assert_eq!(px_at(8, 15), [120, 120, 120, 0xFF]);
    let cr_border = px_at(4, 10);
    assert_eq!(px_at(5, 11), cr_border);
    assert_ne!(cr_border, [120, 120, 120, 0xFF]);
    assert_ne!(cr_border, [66, 66, 66, 0xFF]);

    // Transparent Argb8888 pixel still shows translucent tint cleanly.
    let trans_bgra = vec![0u8; 4 * 4 * 4];
    let trans_spans = [OverlaySpan {
        rect: TileRect {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        },
        mode: TileMode::Jpeg,
    }];
    let trans_rgba = render_overlay_rgba(
        &trans_bgra,
        16,
        4,
        4,
        BufferFormat::Argb8888,
        &trans_spans,
        &[],
    );
    let tint = overlay_tint_rgb(TileMode::Jpeg);
    assert_eq!(&trans_rgba[0..4], &[tint[0], tint[1], tint[2], 204]);
    let inner_off = (4 + 1) * 4;
    assert_eq!(
        &trans_rgba[inner_off..inner_off + 4],
        &[tint[0], tint[1], tint[2], 77]
    );
}

#[test]
fn error_diff_renderer_zero_gain_clamp_and_alpha() {
    let w = 4usize;
    let h = 1usize;
    let stride = w * 4;
    // BGRA pixels:
    // px0: exact match (with differing padding byte 3)
    // px1: db=1, dg=2, dr=3 -> RGBA [30, 20, 10, 255]
    // px2: dr=30 -> clamped at 255
    // px3: RGB exact, da=5 -> [0, 0, 0, 255] for Xrgb8888, [50, 50, 50, 255] for Argb8888
    let src = [
        10, 20, 30, 0xFF, // px0
        10, 20, 30, 0xFF, // px1
        10, 20, 30, 0xFF, // px2
        10, 20, 30, 100, // px3
    ];
    let dec = [
        10, 20, 30, 0x00, // px0
        11, 18, 33, 0xFF, // px1
        10, 20, 60, 0xFF, // px2
        10, 20, 30, 95, // px3
    ];

    let diff_xrgb =
        render_error_diff_rgba(&src, stride, &dec, stride, w, h, BufferFormat::Xrgb8888);
    assert_eq!(
        diff_xrgb,
        vec![
            0, 0, 0, 255, // px0
            30, 20, 10, 255, // px1
            255, 0, 0, 255, // px2
            0, 0, 0, 255, // px3
        ],
    );

    let diff_argb =
        render_error_diff_rgba(&src, stride, &dec, stride, w, h, BufferFormat::Argb8888);
    assert_eq!(&diff_argb[0..4], &[255, 255, 255, 255]); // |255 - 0| * 10 clamped to 255
    assert_eq!(&diff_argb[4..8], &[30, 20, 10, 255]);
    assert_eq!(&diff_argb[8..12], &[255, 0, 0, 255]);
    assert_eq!(&diff_argb[12..16], &[50, 50, 50, 255]);
}

#[test]
fn output_slot_paths_and_median_calculation() {
    assert_eq!(median_ms(&[5.0]), 5.0);
    assert_eq!(median_ms(&[9.0, 1.0, 4.0]), 4.0);
    assert_eq!(median_ms(&[10.0, 2.0, 6.0, 4.0]), 5.0);

    assert_eq!(sanitize_stem("sub/dir/frame 01.png"), "sub_dir_frame_01");
    assert_eq!(sanitize_stem("..."), "frame");

    // 1 frame + `.png` path (not an existing dir) -> direct single file.
    let mut single = OutputSlot::with_dir_flag(PathBuf::from("/tmp/out.png"), 1, false, "overlay");
    assert_eq!(single.next_path("img", 0), PathBuf::from("/tmp/out.png"));

    // 1 frame + `.png` path that is an existing dir -> directory `<label>_<suffix>.png`.
    let mut existing_dir =
        OutputSlot::with_dir_flag(PathBuf::from("/tmp/out.png"), 1, true, "overlay");
    assert_eq!(
        existing_dir.next_path("img", 0),
        PathBuf::from("/tmp/out.png/img_overlay.png"),
    );

    // 1 frame + non-`.png` path -> directory `<label>_<suffix>.png`.
    let mut single_dir = OutputSlot::with_dir_flag(PathBuf::from("/tmp/out_dir"), 1, false, "diff");
    assert_eq!(
        single_dir.next_path("shot.png", 0),
        PathBuf::from("/tmp/out_dir/shot_diff.png"),
    );

    // Multi-frame duplicate stems disambiguate cleanly without overwriting.
    let mut multi = OutputSlot::with_dir_flag(PathBuf::from("/tmp/out_dir"), 2, false, "overlay");
    assert_eq!(
        multi.next_path("dup.png", 0),
        PathBuf::from("/tmp/out_dir/dup_overlay.png"),
    );
    assert_eq!(
        multi.next_path("dup.png", 1),
        PathBuf::from("/tmp/out_dir/dup_f0001_overlay.png"),
    );
}

fn unique_temp_dir(stem: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wprs_speshka_inspect_test_{stem}_{}_{id}",
        std::process::id(),
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_bgra_as_png(path: &Path, width: usize, height: usize, bgra: &[u8], has_alpha: bool) {
    let file = File::create(path).unwrap();
    let mut encoder = Encoder::new(BufWriter::new(file), width as u32, height as u32);
    encoder.set_depth(BitDepth::Eight);
    if has_alpha {
        encoder.set_color(ColorType::Rgba);
        let mut rgba = Vec::with_capacity(width * height * 4);
        for px in bgra.as_chunks::<4>().0 {
            rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&rgba).unwrap();
        writer.finish().unwrap();
    } else {
        encoder.set_color(ColorType::Rgb);
        let mut rgb = Vec::with_capacity(width * height * 3);
        for px in bgra.as_chunks::<4>().0 {
            rgb.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&rgb).unwrap();
        writer.finish().unwrap();
    }
}

fn decode_png_rgba(path: &Path) -> (u32, u32, Vec<u8>) {
    let file = File::open(path).unwrap();
    let decoder = Decoder::new(BufReader::new(file));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, ColorType::Rgba);
    assert_eq!(info.bit_depth, BitDepth::Eight);
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn fill_photo_rect(
    buf: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    seed: u64,
) {
    for ry in 0..rh {
        let row_off = (y0 + ry) * stride;
        let row_seed = mix64(seed ^ ((ry as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
        for rx in 0..rw {
            let grain = mix64(row_seed ^ ((rx as u64).wrapping_mul(0x2545_F491_4F6C_DD1D)));
            let b = ((rx * 255 / rw.max(1)) as i32 + ((grain & 0x1F) as i32 - 16)).clamp(0, 255);
            let g =
                ((ry * 255 / rh.max(1)) as i32 + (((grain >> 5) & 0x1F) as i32 - 16)).clamp(0, 255);
            let r = (((rx + ry) * 255 / (rw + rh).max(1)) as i32
                + (((grain >> 10) & 0x1F) as i32 - 16))
                .clamp(0, 255);
            let off = row_off + (x0 + rx) * 4;
            buf[off] = b as u8;
            buf[off + 1] = g as u8;
            buf[off + 2] = r as u8;
            buf[off + 3] = 0xFF;
        }
    }
}

/// Builds a deterministic 1024x512 BGRA frame (8 tiles of 256x256) exercising
/// every leaf codec (`Solid`, `Palette 1/2/4/8bpp`, `AosZstd`, `JPEG`) plus a
/// mixed `Split` tile combining Solid/Palette and photographic quadrants.
fn make_multi_mode_bgra() -> (usize, usize, Vec<u8>) {
    let w = 1024usize;
    let h = 512usize;
    let stride = w * 4;
    let mut bgra = vec![0u8; h * stride];

    // Tile (0, 0): Solid (1 color).
    for y in 0..256 {
        for x in 0..256 {
            let off = y * stride + x * 4;
            bgra[off..off + 4].copy_from_slice(&[0x30, 0x40, 0x50, 0xFF]);
        }
    }

    // Tile (256, 0): Palette 1bpp (2 colors).
    for y in 0..256 {
        for x in 256..512 {
            let off = y * stride + x * 4;
            let px = if ((x + y) & 1) == 0 {
                [0x10, 0x10, 0x10, 0xFF]
            } else {
                [0xF0, 0xF0, 0xF0, 0xFF]
            };
            bgra[off..off + 4].copy_from_slice(&px);
        }
    }

    // Tile (512, 0): Palette 2bpp (4 colors).
    let pal4_colors = [
        [0x20, 0x20, 0x20, 0xFF],
        [0xE0, 0x30, 0x30, 0xFF],
        [0x30, 0xE0, 0x30, 0xFF],
        [0x30, 0x30, 0xE0, 0xFF],
    ];
    for y in 0..256 {
        for x in 512..768 {
            let off = y * stride + x * 4;
            bgra[off..off + 4].copy_from_slice(&pal4_colors[(x / 8 + y / 8) & 3]);
        }
    }

    // Tile (768, 0): Palette 4bpp (16 colors).
    for y in 0..256 {
        for x in 768..1024 {
            let idx = ((x - 768) / 16) as u8;
            let off = y * stride + x * 4;
            bgra[off..off + 4].copy_from_slice(&[idx * 16, 255 - idx * 16, idx * 8 + 40, 0xFF]);
        }
    }

    // Tile (0, 256): Palette 8bpp (64 colors).
    for y in 256..512 {
        for x in 0..256 {
            let idx = ((x / 4) & 63) as u8;
            let off = y * stride + x * 4;
            bgra[off..off + 4].copy_from_slice(&[
                idx * 4,
                idx.wrapping_mul(7).wrapping_add(30),
                220 - idx * 3,
                0xFF,
            ]);
        }
    }

    // Tile (256, 256): AosZstd (TextSafeNoPalette: 50% flat dark bg + > 256 unique RGB colors in every quadrant).
    for y in 256..512 {
        for x in 256..512 {
            let off = y * stride + x * 4;
            if (y & 1) == 0 {
                bgra[off..off + 4].copy_from_slice(&[0x18, 0x18, 0x1C, 0xFF]);
            } else {
                let lx = (x - 256) as u8;
                let ly = (y - 256) as u8;
                bgra[off..off + 4].copy_from_slice(&[lx, ly.wrapping_mul(2), lx ^ ly, 0xFF]);
            }
        }
    }

    // Tile (512, 256): Photo (JPEG in hybrid, AosZstd in lossless).
    fill_photo_rect(&mut bgra, stride, 512, 256, 256, 256, 0xA11C_E001);

    // Tile (768, 256): Split tile in hybrid (top-left Solid, top-right 1bpp, bottom photo).
    for y in 256..384 {
        for x in 768..896 {
            let off = y * stride + x * 4;
            bgra[off..off + 4].copy_from_slice(&[0x60, 0x20, 0x90, 0xFF]);
        }
        for x in 896..1024 {
            let off = y * stride + x * 4;
            let px = if (x + y) % 3 == 0 {
                [0x14, 0x14, 0x14, 0xFF]
            } else {
                [0xE8, 0xE8, 0xE8, 0xFF]
            };
            bgra[off..off + 4].copy_from_slice(&px);
        }
    }
    fill_photo_rect(&mut bgra, stride, 768, 384, 256, 128, 0xB22D_F002);

    (w, h, bgra)
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_single_png_lossless_and_hybrid_with_overlay_and_diff() {
    let dir = unique_temp_dir("single_png");
    let png_path = dir.join("multi_mode.png");
    let (w, h, bgra) = make_multi_mode_bgra();
    write_bgra_as_png(&png_path, w, h, &bgra, false);

    // 1. Lossless inspection with single-file overlay & diff outputs and 2 iterations.
    let lossless_ov = dir.join("lossless_overlay.png");
    let lossless_df = dir.join("lossless_diff.png");
    let lossless = run_inspect(&InspectArgs {
        mode: CompressionKind::Lossless,
        quality: JpegQuality::default(),
        subsamp: JpegSubsamp::Sub444,
        tile_cache_l2_mib: None,
        sequence: false,
        threads: Some(1),
        iterations: 2,
        overlay_out: Some(lossless_ov.clone()),
        diff_out: Some(lossless_df.clone()),
        json: true,
        inputs: vec![png_path.clone()],
    })
    .unwrap();

    assert_eq!(lossless.frames.len(), 1);
    let f = &lossless.frames[0];
    assert_eq!(f.width, w as u32);
    assert_eq!(f.height, h as u32);
    assert_eq!(f.format, "xrgb8888");
    assert_eq!(f.psnr_db, None);
    assert_eq!(f.ssim, 1.0);
    assert_eq!(f.max_error, 0);
    assert!(f.tile_counts.solid >= 1);
    assert!(f.tile_counts.palette_1bpp >= 1);
    assert!(f.tile_counts.palette_2bpp >= 1);
    assert!(f.tile_counts.palette_4bpp >= 1);
    assert!(f.tile_counts.palette_8bpp >= 1);
    assert!(f.tile_counts.aos_zstd >= 2);
    assert_eq!(f.tile_counts.jpeg, 0);
    assert_eq!(f.overlay_path.as_deref(), Some(lossless_ov.as_path()));
    assert_eq!(f.diff_path.as_deref(), Some(lossless_df.as_path()));

    // JSON roundtrip must succeed cleanly (no non-finite f64s; allow 1-ULP float parse rounding).
    let json = serde_json::to_string(&lossless).unwrap();
    let parsed: InspectReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.mode, lossless.mode);
    assert_eq!(parsed.sequence, lossless.sequence);
    assert_eq!(parsed.iterations, lossless.iterations);
    assert_eq!(parsed.threads, lossless.threads);
    assert_eq!(parsed.frames.len(), lossless.frames.len());
    assert_eq!(parsed.frames[0].tile_counts, lossless.frames[0].tile_counts);
    assert_eq!(
        parsed.frames[0].tile_wire_bytes,
        lossless.frames[0].tile_wire_bytes
    );
    assert_eq!(parsed.frames[0].wire_bytes, lossless.frames[0].wire_bytes);
    assert_eq!(parsed.frames[0].psnr_db, None);
    assert_eq!(parsed.frames[0].max_error, 0);
    assert!((parsed.frames[0].enc_ms - lossless.frames[0].enc_ms).abs() < 1e-9);
    assert!((parsed.frames[0].dec_ms - lossless.frames[0].dec_ms).abs() < 1e-9);
    assert_eq!(parsed.totals.tile_counts, lossless.totals.tile_counts);
    assert_eq!(
        parsed.totals.tile_wire_bytes,
        lossless.totals.tile_wire_bytes
    );
    assert_eq!(
        parsed.totals.total_wire_bytes,
        lossless.totals.total_wire_bytes
    );

    let (ov_w, ov_h, ov_rgba) = decode_png_rgba(&lossless_ov);
    assert_eq!((ov_w, ov_h), (w as u32, h as u32));
    assert!(ov_rgba.iter().any(|&b| b != 0));

    let (df_w, df_h, df_rgba) = decode_png_rgba(&lossless_df);
    assert_eq!((df_w, df_h), (w as u32, h as u32));
    assert!(
        df_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&px| px == [0, 0, 0, 255]),
        "Lossless error-diff PNG must be solid opaque black everywhere.",
    );

    // 2. Hybrid inspection must produce JPEG tiles, finite PSNR/SSIM/MaxE, and non-zero diff in JPEG region only.
    let hybrid_ov = dir.join("hybrid_overlay.png");
    let hybrid_df = dir.join("hybrid_diff.png");
    let hybrid = run_inspect(&InspectArgs {
        mode: CompressionKind::Hybrid,
        quality: JpegQuality::new(80).unwrap(),
        subsamp: JpegSubsamp::Sub420,
        tile_cache_l2_mib: None,
        sequence: false,
        threads: Some(1),
        iterations: 1,
        overlay_out: Some(hybrid_ov.clone()),
        diff_out: Some(hybrid_df.clone()),
        json: true,
        inputs: vec![png_path],
    })
    .unwrap();

    let hf = &hybrid.frames[0];
    assert!(
        hf.tile_counts.solid >= 2,
        "Expected Solid leaf + Split Solid quadrant"
    );
    assert!(
        hf.tile_counts.palette_1bpp >= 2,
        "Expected 1bpp leaf + Split 1bpp quadrant"
    );
    assert!(hf.tile_counts.palette_2bpp >= 1);
    assert!(hf.tile_counts.palette_4bpp >= 1);
    assert!(hf.tile_counts.palette_8bpp >= 1);
    assert!(hf.tile_counts.aos_zstd >= 1);
    assert!(
        hf.tile_counts.jpeg >= 2,
        "Expected Photo leaf + Split JPEG quadrant"
    );
    assert!(hf.psnr_db.is_some_and(f64::is_finite));
    assert!(hf.ssim > 0.0 && hf.ssim < 1.0);
    assert!(hf.max_error > 0);
    assert!(hybrid.totals.psnr_db.is_some_and(f64::is_finite));

    let (hov_w, hov_h, _) = decode_png_rgba(&hybrid_ov);
    assert_eq!((hov_w, hov_h), (w as u32, h as u32));

    let (hdf_w, hdf_h, hdf_rgba) = decode_png_rgba(&hybrid_df);
    assert_eq!((hdf_w, hdf_h), (w as u32, h as u32));
    // Solid tile (0..256, 0..256) must stay exact black in hybrid error-diff.
    for y in 0..256 {
        for x in 0..256 {
            let o = (y * w + x) * 4;
            assert_eq!(&hdf_rgba[o..o + 4], &[0, 0, 0, 255]);
        }
    }
    // Photo tile (512..768, 256..512) must have non-zero amplified error.
    let mut photo_nonzero = false;
    for y in 256..512 {
        for x in 512..768 {
            let o = (y * w + x) * 4;
            if hdf_rgba[o] > 0 || hdf_rgba[o + 1] > 0 || hdf_rgba[o + 2] > 0 {
                photo_nonzero = true;
                break;
            }
        }
        if photo_nonzero {
            break;
        }
    }
    assert!(
        photo_nonzero,
        "Hybrid photo tile must show amplified error in diff PNG."
    );

    // 3. Translucent RGBA PNG -> Argb8888 + Grayscale PNG -> Xrgb8888.
    let argb_path = dir.join("translucent.png");
    let mut argb_bgra = vec![0u8; 32 * 32 * 4];
    for (i, px) in argb_bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *px = [(i & 255) as u8, 80, 160, if i % 2 == 0 { 128 } else { 255 }];
    }
    write_bgra_as_png(&argb_path, 32, 32, &argb_bgra, true);

    let gray_path = dir.join("gray.png");
    {
        let file = File::create(&gray_path).unwrap();
        let mut enc = Encoder::new(BufWriter::new(file), 16, 16);
        enc.set_color(ColorType::Grayscale);
        enc.set_depth(BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        let data: Vec<u8> = (0u8..=255).collect();
        writer.write_image_data(&data).unwrap();
        writer.finish().unwrap();
    }

    let fmt_rep = run_inspect(&InspectArgs {
        mode: CompressionKind::Lossless,
        quality: JpegQuality::default(),
        subsamp: JpegSubsamp::Sub444,
        tile_cache_l2_mib: None,
        sequence: false,
        threads: Some(1),
        iterations: 1,
        overlay_out: None,
        diff_out: None,
        json: false,
        inputs: vec![argb_path, gray_path],
    })
    .unwrap();
    assert_eq!(fmt_rep.frames.len(), 2);
    assert_eq!(fmt_rep.frames[0].format, "argb8888");
    assert_eq!(fmt_rep.frames[0].max_error, 0);
    assert_eq!(fmt_rep.frames[1].format, "xrgb8888");
    assert_eq!(fmt_rep.frames[1].max_error, 0);

    // Teardown scratch directory; ignore cleanup failure in test teardown.
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_png_directory_sequence_unchanged_copy_rect_and_cache_hit() {
    let dir = unique_temp_dir("png_seq");
    let seq_dir = dir.join("frames");
    fs::create_dir_all(&seq_dir).unwrap();

    let w = 512usize;
    let h = 512usize;
    let stride = w * 4;

    // Frame 0: rich non-repeating texture across 4 full 256x256 tiles.
    let mut f0 = vec![0u8; h * stride];
    fill_photo_rect(&mut f0, stride, 0, 0, w, h, 0x1001);

    // Frame 1: exact duplicate of Frame 0 -> unchanged incremental frame.
    let f1 = f0.clone();

    // Frame 2: vertically scrolled up by 64 px (rows 64..512 -> 0..448) + new bottom strip -> CopyRect.
    let mut f2 = vec![0u8; h * stride];
    let shift = 64usize;
    f2[..(h - shift) * stride].copy_from_slice(&f0[shift * stride..]);
    fill_photo_rect(&mut f2, stride, 0, h - shift, w, shift, 0x2002);

    // Frame 3: completely distinct texture overwriting all 4 tiles.
    let mut f3 = vec![0u8; h * stride];
    fill_photo_rect(&mut f3, stride, 0, 0, w, h, 0x3003);

    // Frame 4: back to Frame 0 -> hits cached 256x256 tiles from Frame 0!
    let f4 = f0.clone();

    write_bgra_as_png(&seq_dir.join("00_base.png"), w, h, &f0, false);
    write_bgra_as_png(&seq_dir.join("01_same.png"), w, h, &f1, false);
    write_bgra_as_png(&seq_dir.join("02_scroll.png"), w, h, &f2, false);
    write_bgra_as_png(&seq_dir.join("03_other.png"), w, h, &f3, false);
    write_bgra_as_png(&seq_dir.join("04_return.png"), w, h, &f4, false);

    let ov_dir = dir.join("overlays");
    let df_dir = dir.join("diffs");
    let report = run_inspect(&InspectArgs {
        mode: CompressionKind::Lossless,
        quality: JpegQuality::default(),
        subsamp: JpegSubsamp::Sub444,
        tile_cache_l2_mib: Some(TileCacheL2MiB::new(8).unwrap()),
        sequence: true,
        threads: Some(1),
        iterations: 2,
        overlay_out: Some(ov_dir.clone()),
        diff_out: Some(df_dir.clone()),
        json: true,
        inputs: vec![seq_dir],
    })
    .unwrap();

    assert_eq!(report.frames.len(), 5);
    assert_eq!(report.totals.unchanged_frames, 1);
    assert_eq!(report.frames[0].label, "00_base.png");
    assert!(!report.frames[0].incremental);
    assert!(report.frames[1].unchanged);
    assert_eq!(report.frames[1].wire_bytes, 0);
    assert_eq!(report.frames[1].compression_ratio, None);
    assert!(
        report.frames[2].tile_counts.copy_rect > 0,
        "Scrolled frame must emit at least one CopyRect.",
    );
    assert!(
        report.frames[4].tile_counts.cache_hit > 0,
        "Returning to cached frame 0 tiles must hit ServerTileCache.",
    );

    for f in &report.frames {
        assert_eq!(f.psnr_db, None);
        assert_eq!(f.ssim, 1.0);
        assert_eq!(f.max_error, 0);
        let ov_path = f.overlay_path.as_ref().expect("overlay_path must be set");
        let df_path = f.diff_path.as_ref().expect("diff_path must be set");
        let (ow, oh, _) = decode_png_rgba(ov_path);
        let (dw, dh, drgba) = decode_png_rgba(df_path);
        assert_eq!((ow, oh), (w as u32, h as u32));
        assert_eq!((dw, dh), (w as u32, h as u32));
        assert!(
            drgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&p| p == [0, 0, 0, 255])
        );
    }
    assert!(ov_dir.join("00_base_overlay.png").is_file());
    assert!(df_dir.join("04_return_diff.png").is_file());

    // Empty directory must fail cleanly.
    let empty_dir = dir.join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    let empty_err = run_inspect(&InspectArgs {
        mode: CompressionKind::Lossless,
        quality: JpegQuality::default(),
        subsamp: JpegSubsamp::Sub444,
        tile_cache_l2_mib: None,
        sequence: false,
        threads: Some(1),
        iterations: 1,
        overlay_out: None,
        diff_out: None,
        json: false,
        inputs: vec![empty_dir],
    });
    assert!(empty_err.is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wire_trace_inspection_with_magic_detection_and_outputs() {
    let dir = unique_temp_dir("wire_trace");
    let trace_path = dir.join("session.wprst");

    let w = 256usize;
    let h = 256usize;
    let stride = w * 4;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let l2_cfg = TileCacheConfig::from_l2_bytes(8 * 1024 * 1024);
    let hdr = WireTraceHeader::for_current_process(8 * 1024 * 1024, l2_cfg);

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut cache = ServerTileCache::with_config(l2_cfg);
    let mut shadow1 = ShadowBuffer::new();
    let mut shadow2 = ShadowBuffer::new();

    let mut f0 = vec![0u8; h * stride];
    fill_photo_rect(&mut f0, stride, 0, 0, w, h, 0x5501);
    let mut f1 = vec![0u8; h * stride];
    fill_photo_rect(&mut f1, stride, 0, 0, w, h, 0x5502);
    let f2 = f0.clone();

    let encode_full = |ts: u64,
                       sid: WlSurfaceId,
                       px: &[u8],
                       sh: &mut ShadowBuffer,
                       srv_cache: &mut ServerTileCache,
                       compressor: &mut ShardingCompressor| {
        let mut stream_opt = None;
        filtering::filter_and_compress_full_streaming(
            BufferPointer::from_slice(px),
            1,
            sid.0,
            meta,
            CompressionMode::Lossless,
            Some(sh),
            Some(srv_cache),
            compressor,
            |s| stream_opt = Some(s),
        );
        let s = stream_opt.unwrap();
        let tiles: Vec<CompressedTile> = s.tiles.into_iter().collect();
        let wb = wire_trace::tile_frame_wire_bytes(&s.header, &tiles);
        WireTraceRecord::TileFrame {
            timestamp_ns: ts,
            wire_bytes: wb,
            header: s.header,
            tiles,
        }
    };

    let rec0 = encode_full(
        1_000_000,
        WlSurfaceId(10),
        &f0,
        &mut shadow1,
        &mut cache,
        &mut comp,
    );
    let mut stream_inc = None;
    let inc = filtering::filter_and_compress_incremental_streaming(
        BufferPointer::from_slice(&f1),
        1,
        10,
        meta,
        CompressionMode::Lossless,
        None,
        &mut shadow1,
        Some(&mut cache),
        &mut comp,
        |s| stream_inc = Some(s),
    );
    assert!(!inc.is_unchanged());
    let s1 = stream_inc.unwrap();
    let tiles1: Vec<CompressedTile> = s1.tiles.into_iter().collect();
    let rec1 = WireTraceRecord::TileFrame {
        timestamp_ns: 2_000_000,
        wire_bytes: wire_trace::tile_frame_wire_bytes(&s1.header, &tiles1),
        header: s1.header,
        tiles: tiles1,
    };
    let rec2 = encode_full(
        3_000_000,
        WlSurfaceId(20),
        &f2,
        &mut shadow2,
        &mut cache,
        &mut comp,
    );

    {
        let file = File::create(&trace_path).unwrap();
        let mut writer = WireTraceWriter::new(BufWriter::new(file), &hdr).unwrap();
        writer.write_record(&rec0).unwrap();
        writer.write_record(&rec1).unwrap();
        writer.write_record(&rec2).unwrap();
        writer.flush().unwrap();
    }

    // Also copy to an extension-less `.bin` path to verify WIRE_TRACE_MAGIC detection.
    let magic_path = dir.join("captured_stream.bin");
    fs::copy(&trace_path, &magic_path).unwrap();

    let ov_dir = dir.join("trace_ov");
    let df_dir = dir.join("trace_df");
    let lossless = run_inspect(&InspectArgs {
        mode: CompressionKind::Lossless,
        quality: JpegQuality::default(),
        subsamp: JpegSubsamp::Sub444,
        tile_cache_l2_mib: None,
        sequence: false,
        threads: Some(1),
        iterations: 2,
        overlay_out: Some(ov_dir),
        diff_out: Some(df_dir),
        json: true,
        inputs: vec![trace_path.clone()],
    })
    .unwrap();

    assert_eq!(lossless.frames.len(), 3);
    assert_eq!(lossless.totals.psnr_db, None);
    assert_eq!(lossless.totals.ssim, 1.0);
    assert_eq!(lossless.totals.max_error, 0);
    // Surface 20 frame 2 matches surface 10 frame 0 -> cross-surface ServerTileCache hit!
    assert!(
        lossless.frames[2].tile_counts.cache_hit > 0,
        "Surface 20 matching cached Surface 10 tile must hit ServerTileCache.",
    );
    for f in &lossless.frames {
        let (ow, oh, _) = decode_png_rgba(f.overlay_path.as_ref().unwrap());
        let (dw, dh, drgba) = decode_png_rgba(f.diff_path.as_ref().unwrap());
        assert_eq!((ow, oh), (w as u32, h as u32));
        assert_eq!((dw, dh), (w as u32, h as u32));
        assert!(
            drgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&p| p == [0, 0, 0, 255])
        );
    }

    // Magic-detected `.bin` trace inspected under Hybrid mode must re-encode as JPEG.
    let hybrid_magic = run_inspect(&InspectArgs {
        mode: CompressionKind::Hybrid,
        quality: JpegQuality::new(82).unwrap(),
        subsamp: JpegSubsamp::Sub420,
        tile_cache_l2_mib: Some(TileCacheL2MiB::new(0).unwrap()),
        sequence: false,
        threads: Some(1),
        iterations: 1,
        overlay_out: None,
        diff_out: None,
        json: false,
        inputs: vec![magic_path],
    })
    .unwrap();
    assert_eq!(hybrid_magic.frames.len(), 3);
    assert!(hybrid_magic.totals.tile_counts.jpeg >= 3);
    assert!(hybrid_magic.totals.psnr_db.is_some_and(f64::is_finite));
    assert!(hybrid_magic.totals.max_error > 0);

    let _ = fs::remove_dir_all(&dir);
}

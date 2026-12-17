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

use std::mem::MaybeUninit;
use std::num::NonZeroUsize;

use super::*;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::band_reprow::filter_band_reprow_leaf_dict;
use crate::filtering::band_reprow::unfilter_band_reprow_leaf_with_dict;
use crate::filtering::decode::ValidatedTileStream;
use crate::filtering::decode::decompress_and_unfilter_streaming;
use crate::filtering::encode::filter_and_compress_full_streaming;
use crate::filtering::encode::filter_and_compress_incremental_streaming;
use crate::filtering::phase_a::ShadowBuffer;
use crate::filtering::tile_cache::ClientTileCache;
use crate::filtering::tile_cache::ServerTileCache;
use crate::filtering::view::DisjointImageMut;
use crate::serialization::CompressionMode;
use crate::serialization::framing::BAND_REPROW_PAD_MIN_H;
use crate::serialization::framing::BandDictKind;
use crate::serialization::framing::BandDictMeta;
use crate::serialization::framing::BandDictOp;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::sharding_compression::DecompressorWorkerState;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

/// Synthesizes a deterministic text-like BGRA frame (`w x h`) with crisp
/// monospace-style glyph rows, a uniform background, and an optional split-pane
/// region (differing vertical line spacing on left vs right halves of a tile to
/// trigger intra-tile `x_split` on `BigRow` `h > 48`).
fn make_synthetic_text_frame(
    w: usize,
    h: usize,
    bg: [u8; 3],
    fg: [u8; 3],
    seed: u32,
    split_pane: bool,
    with_alpha: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    let bg_px = [bg[0], bg[1], bg[2], 0xFF];
    for (y, row) in out.chunks_exact_mut(w * 4).enumerate() {
        if !split_pane && !with_alpha {
            let local_y = y % 18;
            if !(2..14).contains(&local_y) {
                let (pixels, _) = row.as_chunks_mut::<4>();
                pixels.fill(bg_px);
                continue;
            }
        }
        let (pixels, _) = row.as_chunks_mut::<4>();
        for (x, px) in pixels.iter_mut().enumerate() {
            let mut rgb = bg;
            let a = if with_alpha && (y & 7) == 3 && (x & 15) == 5 {
                0xC0
            } else {
                0xFF
            };

            let in_right_pane = split_pane && (x % TILE_W) >= 128;
            let row_pitch = if in_right_pane { 22 } else { 18 };
            let local_y = if in_right_pane {
                (y + 7) % row_pitch
            } else {
                y % row_pitch
            };
            let line_idx = (y / row_pitch) as u32;

            // Leave blank separator rows between text lines (`local_y in 2..14`).
            let glyph_h = if in_right_pane { 14 } else { 12 };
            if local_y >= 2 && local_y < 2 + glyph_h {
                let col_in_cell = x % 9;
                let cell_idx = (x / 9) as u32;
                let glyph_id = (line_idx
                    .wrapping_mul(31)
                    .wrapping_add(cell_idx.wrapping_mul(17))
                    .wrapping_add(seed))
                    % 29;
                // Deterministic stroke mask per glyph (columns 1..7 inside 9px cell).
                if glyph_id < 24 && (1..7).contains(&col_in_cell) {
                    let gy = (local_y - 2) as u32;
                    let gx = (col_in_cell - 1) as u32;
                    let bit = ((glyph_id.wrapping_mul(2654435761) >> ((gy * 3 + gx) & 23)) & 3)
                        != 0
                        && (gx == 0
                            || gx == 5
                            || gy == 0
                            || gy == 5
                            || (gx + gy + glyph_id).is_multiple_of(3));
                    if bit {
                        // Use >256 realistic syntax-highlighted antialiased colors per tile
                        // (64 distinct syntax tints x 6 AA shades = 384 > 256) so tiles exercise
                        // the non-palette BandRepRow path instead of collapsing to Palette.
                        let tint_idx = (line_idx.wrapping_mul(13).wrapping_add(cell_idx)) & 63;
                        let fg_tint = [
                            fg[0].wrapping_sub(((tint_idx & 7) * 14) as u8),
                            fg[1].wrapping_sub((((tint_idx >> 3) & 7) * 12) as u8),
                            fg[2].wrapping_sub((((tint_idx ^ (tint_idx >> 3)) & 7) * 10) as u8),
                        ];
                        let shade = match (gx, gy % 3) {
                            (0 | 5, 0) => 176u16,
                            (0 | 5, 1) => 204u16,
                            (0 | 5, _) => 228u16,
                            (_, 0) => 240u16,
                            (_, 1) => 248u16,
                            (_, _) => 255u16,
                        };
                        let inv = 255 - shade;
                        rgb = [
                            ((u16::from(fg_tint[0]) * shade + u16::from(bg[0]) * inv) / 255) as u8,
                            ((u16::from(fg_tint[1]) * shade + u16::from(bg[1]) * inv) / 255) as u8,
                            ((u16::from(fg_tint[2]) * shade + u16::from(bg[2]) * inv) / 255) as u8,
                        ];
                    }
                }
            }

            // Paint a vertical pane divider at x % 256 == 128 when split_pane is enabled.
            if split_pane && (x % TILE_W) == 128 {
                rgb = [
                    bg[0].wrapping_add(30),
                    bg[1].wrapping_add(30),
                    bg[2].wrapping_add(30),
                ];
            }

            *px = [rgb[0], rgb[1], rgb[2], a];
        }
    }
    out
}

#[test]
fn test_compute_dict_pad_h_from_hist_p90c_and_hidpi_cap() {
    // Empty histogram -> 0 (disables uniform padding).
    let empty = [0u64; MAX_PAD_H + 1];
    assert_eq!(compute_dict_pad_h_from_hist(&empty), 0);

    // Tight modal height 15 (95% at 15, 5% outliers at 40) -> p90 = 15, cap = 24 -> 15.
    let mut h1 = [0u64; MAX_PAD_H + 1];
    h1[15] = 950;
    h1[40] = 50;
    assert_eq!(compute_dict_pad_h_from_hist(&h1), 15);

    // Bimodal with long tail (modal 14 -> cap = 14*3/2+2 = 23; p90 = 36) -> capped at 23.
    let mut h2 = [0u64; MAX_PAD_H + 1];
    h2[14] = 600;
    h2[20] = 200;
    h2[36] = 200;
    assert_eq!(compute_dict_pad_h_from_hist(&h2), 23);

    // HiDPI font (modal 32 -> cap = min(50, 48) = 48; p90 = 44) -> 44 (above old 24 cap!).
    let mut h3 = [0u64; MAX_PAD_H + 1];
    h3[32] = 700;
    h3[44] = 300;
    assert_eq!(compute_dict_pad_h_from_hist(&h3), 44);

    // Extreme HiDPI (modal 48) -> capped strictly at MAX_BAND_DICT_PAD_H (48).
    let mut h4 = [0u64; MAX_PAD_H + 1];
    h4[48] = 1000;
    assert_eq!(compute_dict_pad_h_from_hist(&h4), MAX_BAND_DICT_PAD_H);
}

#[test]
fn test_hash_ink_bytes_and_debruijn_path_cover_invariants() {
    // Hash stability and sensitivity to byte position and length.
    let a = b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEF";
    let mut b = *a;
    b[41] ^= 1;
    assert_ne!(hash_ink_bytes(a), hash_ink_bytes(&b));
    assert_ne!(hash_ink_bytes(&a[..39]), hash_ink_bytes(&a[..40]));
    assert_eq!(hash_ink_bytes(&[]), hash_ink_bytes(&[]));
    for len in 1..=64 {
        let mut s1 = vec![0u8; len];
        let mut s2 = vec![0u8; len];
        for i in 0..len {
            s1[i] = (i as u8).wrapping_mul(37).wrapping_add(11);
            s2[i] = s1[i];
        }
        s2[len - 1] ^= 0x80;
        assert_ne!(hash_ink_bytes(&s1), hash_ink_bytes(&s2));
    }

    // De Bruijn greedy max-weight directed path cover:
    // Items 0,1,2 form a 3-cycle with weights 0->1 (100), 1->2 (90), 2->0 (10),
    // plus branch 0->3 (50) and 3->4 (80).
    // Greedy must accept (0->1, 100), (1->2, 90), (3->4, 80), reject (0->3) due
    // to out_deg[0] == 1, and reject (2->0) due to cycle check!
    let mut adj = AdjTable::with_capacity(16);
    for _ in 0..100 {
        adj.inc(10, 11);
    }
    for _ in 0..90 {
        adj.inc(11, 12);
    }
    for _ in 0..80 {
        adj.inc(13, 14);
    }
    for _ in 0..50 {
        adj.inc(10, 13);
    }
    for _ in 0..10 {
        adj.inc(12, 10);
    }
    let mut chains = vec![
        Chain {
            cids: vec![10],
            max_freq: 100,
            sum_freq: 100,
            pad_h: 16,
            alive: true,
        },
        Chain {
            cids: vec![11],
            max_freq: 90,
            sum_freq: 90,
            pad_h: 16,
            alive: true,
        },
        Chain {
            cids: vec![12],
            max_freq: 80,
            sum_freq: 80,
            pad_h: 16,
            alive: true,
        },
        Chain {
            cids: vec![13],
            max_freq: 70,
            sum_freq: 70,
            pad_h: 16,
            alive: true,
        },
        Chain {
            cids: vec![14],
            max_freq: 60,
            sum_freq: 60,
            pad_h: 16,
            alive: true,
        },
    ];
    link_chains_stream(&mut chains, &adj);

    // Every item must appear in exactly one alive chain (exact partition, zero cycles).
    let mut seen = [false; 5];
    let mut alive_seqs: Vec<Vec<u32>> = Vec::new();
    for ch in &chains {
        if !ch.alive {
            continue;
        }
        for &cid in &ch.cids {
            let idx = (cid - 10) as usize;
            assert!(!seen[idx], "duplicate item {idx} in De Bruijn chains");
            seen[idx] = true;
        }
        alive_seqs.push(ch.cids.clone());
    }
    assert!(seen.iter().all(|&v| v));
    alive_seqs.sort();
    assert_eq!(alive_seqs, vec![vec![10, 11, 12], vec![13, 14]]);
}

#[test]
fn test_build_raw_band_dict_and_xsplit_miri_safe() {
    // Native runs a full 320x320 4-tile grid (256x256 + 64x256 + 256x64 + 64x64).
    // Under Miri, use 256x64 (> BigRow h=24, full 256px split at x=128) plus four
    // views including odd-tail widths (165, 69) so every unsafe/x_split/cross-row
    // code path runs cleanly within CI Miri budgets.
    let (w, h) = if cfg!(miri) {
        (256usize, 64usize)
    } else {
        (320usize, 320usize)
    };
    let bg = [30, 32, 36];
    let fg = [220, 224, 232];
    let frame = make_synthetic_text_frame(w, h, bg, fg, 1, true, false);
    let ptr = frame.as_ptr().cast::<Vec4u8>();
    // SAFETY: `frame` has exact length `w * h * 4` and lives for the test body.
    let aos = unsafe { BufferPointer::new(&ptr, w * h) };
    let img = ImagePointer::new(aos, w, h, w);

    // Verify the split-pane 256px tile actually triggers x_split near x = 128.
    let split_h = h.min(256);
    // SAFETY: `img` is at least `256 x split_h`, so the top-left region is in bounds.
    let sx = unsafe {
        find_x_split_fast_with(
            crate::filtering::arch::ScalarKernel,
            img.row_ptr(0),
            w,
            256,
            split_h,
        )
    };
    assert!(
        (120..=136).contains(&sx),
        "expected split-pane x_split near 128, got {sx}"
    );

    let built = if cfg!(miri) {
        let views = [
            (
                img,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 165,
                    h: 64,
                },
                0u16,
            ),
            (
                img,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 69,
                    h: 48,
                },
                0u16,
            ),
            (
                img,
                TileRect {
                    x: 45,
                    y: 0,
                    w: 69,
                    h: 48,
                },
                1u16,
            ),
            (
                img,
                TileRect {
                    x: 9,
                    y: 0,
                    w: 69,
                    h: 48,
                },
                1u16,
            ),
        ];
        build_raw_band_dict_from_views_with(
            crate::filtering::arch::ScalarKernel,
            &views,
            32 * 1024,
            None,
        )
        .expect("synthetic split-pane views must produce a raw band dict")
    } else {
        build_raw_band_dict_with(crate::filtering::arch::ScalarKernel, img, 32 * 1024)
            .expect("synthetic split-pane text frame must produce a raw band dict")
    };

    assert_eq!(built.meta.dict_bg, bg);
    assert!(
        (BAND_REPROW_PAD_MIN_H as u8..=MAX_BAND_DICT_PAD_H).contains(&built.meta.dict_pad_h),
        "unexpected dict_pad_h={}",
        built.meta.dict_pad_h
    );
    assert!(!built.raw_dict.is_empty() && built.raw_dict.len() <= 32 * 1024);
    assert_eq!(built.seed_tiles.len(), 4);
}

#[test]
fn test_ski_rental_trigger_and_client_band_dict_rejections_miri_safe() {
    let mut srv = ServerBandDictTable::new();
    let c = ClientId(1);
    let s_popup = WlSurfaceId(10);
    let s_editor = WlSurfaceId(11);
    let s_slow = WlSurfaceId(12);

    // 1. 1-frame transient popup: Frame 0 rent is tracked separately and capped
    //    at SKI_RENTAL_BUY_BYTES / 2, so a 1-frame popup never triggers a build
    //    even with huge BandRepRow bytes.
    const FRAME_4K_PX: u64 = 3840 * 2160;
    assert!(!srv.should_build_surface_dict(
        c,
        s_popup,
        SKI_RENTAL_FAST_BUY_MIN_PIXELS * 4,
        FRAME_4K_PX
    ));
    srv.record_band_reprow_rent(c, s_popup, 500_000);
    // Still needs Frame >= 2; with < 16 full-tile pixels (e.g., 128px scroll
    // strip or popup) and 0 post-Frame-0 rent, does NOT buy yet.
    assert!(!srv.should_build_surface_dict(c, s_popup, 3840 * 128, FRAME_4K_PX));
    // Surface destroyed after 1 frame -> no pending retires emitted.
    srv.retire_surface(c, s_popup);
    let mut ops = Vec::new();
    srv.drain_pending_retires(&mut ops, 0);
    assert!(ops.is_empty());

    // 2. Sustained IDE/editor surface: Frame 0 caps first_frame_rent at half
    //    buy threshold -> Frame 1 with >= SKI_RENTAL_FAST_BUY_MIN_PIXELS
    //    (1 MiPx = 16 full tiles) triggers fast buy immediately.
    srv.record_band_reprow_rent(c, s_editor, 300_000);
    assert!(!srv.should_build_surface_dict(c, s_editor, 0, FRAME_4K_PX));
    assert!(srv.should_build_surface_dict(
        c,
        s_editor,
        SKI_RENTAL_FAST_BUY_MIN_PIXELS,
        FRAME_4K_PX
    ));

    // 3. Narrow incremental scroll burst on a 4K window (e.g., 6–10 frames of
    //    ~25 KiB each): Frame 0's one-time full paint does NOT count toward the
    //    narrow-strip threshold; only sustained post-Frame-0 incremental rent
    //    >= SKI_RENTAL_INCREMENTAL_BUY_BYTES (256 KiB) triggers a build, and a
    //    0-miss cache-hit frame (e.g., popup_close) never triggers.
    srv.record_band_reprow_rent(c, s_slow, 300_000);
    let strip_px = 3 * TILE_PIXELS as u64;
    assert!(!srv.should_build_surface_dict(c, s_slow, strip_px, FRAME_4K_PX));
    srv.record_band_reprow_rent(c, s_slow, SKI_RENTAL_INCREMENTAL_BUY_BYTES - 1);
    assert!(!srv.should_build_surface_dict(c, s_slow, strip_px, FRAME_4K_PX));
    srv.record_band_reprow_rent(c, s_slow, 1);
    assert!(!srv.should_build_surface_dict(c, s_slow, 0, FRAME_4K_PX));
    assert!(srv.should_build_surface_dict(c, s_slow, strip_px, FRAME_4K_PX));

    // 4. Small window (< 16 tiles total, e.g. 1325x512) redrawing >= 50% of its
    //    viewport still uses the fast SKI_RENTAL_BUY_BYTES regime.
    let s_small = WlSurfaceId(13);
    let small_frame_px = 1325 * 512;
    srv.record_band_reprow_rent(c, s_small, SKI_RENTAL_BUY_BYTES / 2);
    assert!(!srv.should_build_surface_dict(c, s_small, small_frame_px, small_frame_px));
    srv.record_band_reprow_rent(c, s_small, SKI_RENTAL_BUY_BYTES / 2);
    assert!(srv.should_build_surface_dict(c, s_small, small_frame_px, small_frame_px));

    // 4. ClientBandDictTable untrusted wire rejections (pure-Rust / Miri-safe).
    let mut cli = ClientBandDictTable::new();
    let meta = BandDictMeta {
        dict_bg: [30, 32, 36],
        dict_pad_h: 16,
    };
    let valid_def = |dict_id: u32| BandDictOp::Define {
        dict_id,
        kind: BandDictKind::RawContent,
        meta,
        data: EncodedBytes::Uncompressed(vec![0x42; 64]),
    };

    // dict_id == 0 rejected.
    assert!(cli.apply_ops(&[valid_def(0)]).is_err());
    // Invalid dict_pad_h rejected.
    assert!(
        cli.apply_ops(&[BandDictOp::Define {
            dict_id: 1,
            kind: BandDictKind::RawContent,
            meta: BandDictMeta {
                dict_bg: [0, 0, 0],
                dict_pad_h: 2, // invalid: must be 0 or 3..=48
            },
            data: EncodedBytes::Uncompressed(vec![1; 32]),
        }])
        .is_err()
    );
    // Empty dict rejected.
    assert!(
        cli.apply_ops(&[BandDictOp::Define {
            dict_id: 1,
            kind: BandDictKind::RawContent,
            meta,
            data: EncodedBytes::Uncompressed(Vec::new()),
        }])
        .is_err()
    );
    // Oversized dict (> MAX_BAND_DICT_RAW_BYTES) rejected.
    assert!(
        cli.apply_ops(&[BandDictOp::Define {
            dict_id: 1,
            kind: BandDictKind::RawContent,
            meta,
            data: EncodedBytes::Uncompressed(vec![0u8; MAX_BAND_DICT_RAW_BYTES + 1]),
        }])
        .is_err()
    );
    // Retire unknown dict_id rejected.
    assert!(
        cli.apply_ops(&[BandDictOp::Retire { dict_id: 99 }])
            .is_err()
    );

    // Valid Define -> active + live.
    cli.apply_ops(&[valid_def(1)]).unwrap();
    assert_eq!(cli.active_count(), 1);
    assert_eq!(cli.live_count(), 1);
    assert!(cli.get_active(1).is_some());
    // Duplicate active Define rejected.
    assert!(cli.apply_ops(&[valid_def(1)]).is_err());

    // Pin with L2 ref, then Retire: stays live (pinned) until ref drops to 0.
    cli.inc_l2_ref(1);
    assert_eq!(cli.l2_refcount(1), 1);
    cli.apply_ops(&[BandDictOp::Retire { dict_id: 1 }]).unwrap();
    assert_eq!(cli.active_count(), 0);
    assert_eq!(cli.live_count(), 1);
    assert!(cli.get_active(1).is_none());
    assert!(cli.get_live(1).is_some());
    // Duplicate Define while pinned rejected; double Retire rejected.
    assert!(cli.apply_ops(&[valid_def(1)]).is_err());
    assert!(cli.apply_ops(&[BandDictOp::Retire { dict_id: 1 }]).is_err());
    // Dec L2 ref -> auto-evicted cleanly!
    cli.dec_l2_ref(1);
    assert_eq!(cli.live_count(), 0);
    assert!(cli.get_live(1).is_none());

    // Enforce MAX_CLIENT_LIVE_BAND_DICTS (32) cap cleanly.
    for id in 1..=(MAX_CLIENT_LIVE_BAND_DICTS as u32) {
        cli.apply_ops(&[valid_def(id)]).unwrap();
    }
    assert_eq!(cli.live_count(), MAX_CLIENT_LIVE_BAND_DICTS);
    assert!(
        cli.apply_ops(&[valid_def(MAX_CLIENT_LIVE_BAND_DICTS as u32 + 1)])
            .is_err()
    );
    cli.clear();
    assert_eq!(cli.live_count(), 0);
    assert_eq!(cli.active_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_session_cdict_roundtrip_lan_wan_raw_finalized_alpha_xsplit_and_lifecycle() {
    let w = 512usize;
    let h = 512usize;
    let bg = [28, 30, 34];
    let fg = [225, 228, 235];
    let f0_opaque = make_synthetic_text_frame(w, h, bg, fg, 1, true, false);
    let f1_opaque = make_synthetic_text_frame(w, h, bg, fg, 2, true, false);
    let f2_opaque = make_synthetic_text_frame(w, h, bg, fg, 3, true, false);
    let f0_alpha = make_synthetic_text_frame(w, h, bg, fg, 10, true, true);
    let f1_alpha = make_synthetic_text_frame(w, h, bg, fg, 11, true, true);

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // Verify LAN (dfast) + WAN (lazy RowMF), RawContent + FullDict (finalized),
    // opaque + translucent, full frames + short/narrow crops, and interleaved
    // compress_literal_only + CDict with zero stage_wrong or dict bleed!
    for finalize in [false, true] {
        for wan_mode in [false, true] {
            for (format, frames) in [
                (
                    BufferFormat::Xrgb8888,
                    vec![f0_opaque.clone(), f1_opaque.clone(), f2_opaque.clone()],
                ),
                (
                    BufferFormat::Argb8888,
                    vec![f0_alpha.clone(), f1_alpha.clone()],
                ),
            ] {
                let meta = BufferMetadata {
                    width: w as i32,
                    height: h as i32,
                    stride: (w * 4) as i32,
                    format,
                };
                let ptr = frames[0].as_ptr().cast::<Vec4u8>();
                // SAFETY: `frames[0]` has exact length `w * h * 4`.
                let aos = unsafe { BufferPointer::new(&ptr, w * h) };
                let img = ImagePointer::new(aos, w, h, w);
                let built = build_surface_band_dict(img, arch::Tier::detect(), 64 * 1024, finalize)
                    .expect("synthetic frame must build dict");
                let (dmeta, dkind, raw_dict) = (built.meta, built.kind, built.raw_dict);
                if finalize {
                    assert_eq!(dkind, BandDictKind::FullDict);
                } else {
                    assert_eq!(dkind, BandDictKind::RawContent);
                }
                let srv_dict = ServerBandDict::new(7, dmeta, dkind, raw_dict.clone()).unwrap();
                assert_eq!(srv_dict.kind(), dkind);
                let _ = srv_dict.lan_cdict();
                let wire_dict = compress_wire_dict(&raw_dict);
                let cli_dict = ClientBandDict::from_wire(dmeta, dkind, &wire_dict).unwrap();

                // Test full 256x256 tile (with BigRow x_split), 256x20 crop, and 128x24 crop.
                let has_alpha = format == BufferFormat::Argb8888;
                let mut dec_st = DecompressorWorkerState::new(0).unwrap();
                for frame_px in &frames {
                    let fp = frame_px.as_ptr().cast::<Vec4u8>();
                    // SAFETY: `frame_px` has exact length `w * h * 4`.
                    let faos = unsafe { BufferPointer::new(&fp, w * h) };
                    let fimg = ImagePointer::new(faos, w, h, w);
                    for rect in [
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
                            h: 20,
                        },
                        TileRect {
                            x: 64,
                            y: 256,
                            w: 128,
                            h: 24,
                        },
                    ] {
                        let leaf_slot = std::sync::Mutex::new(None);
                        comp.pool.execute(1, |st| {
                            // Exercise `compress_literal_only` right before `CDict` to verify
                            // `35.1.A` session reset + detach avoids `ZSTD_error_stage_wrong`.
                            st.filt_bgr.resize(1024 + 64, 0x5A);
                            let _ = st.compress_aos_bgr(1024, true);
                            let leaf = if has_alpha {
                                filter_band_reprow_leaf_dict::<true>(
                                    arch::Tier::detect(),
                                    fimg,
                                    rect,
                                    &srv_dict,
                                    &[],
                                    wan_mode,
                                    false,
                                    st,
                                )
                            } else {
                                filter_band_reprow_leaf_dict::<false>(
                                    arch::Tier::detect(),
                                    fimg,
                                    rect,
                                    &srv_dict,
                                    &[],
                                    wan_mode,
                                    false,
                                    st,
                                )
                            };
                            // Exercise `compress_literal_only` right after `CDict` AND verify
                            // standalone Zstd decode (zero lingering CDict dictID/entropy bleed!).
                            let lit_raw: Vec<u8> =
                                (0..1024usize).map(|i| ((i * 3) & 0x1F) as u8).collect();
                            st.filt_bgr.resize(1024 + 64, 0);
                            st.filt_bgr[..1024].copy_from_slice(&lit_raw);
                            let lit_enc = st.compress_aos_bgr(1024, true);
                            if let EncodedBytes::Zstd(z) = lit_enc {
                                let mut dec_lit = vec![0u8; 1024];
                                let mut d = DecompressorWorkerState::new(0).unwrap();
                                let n = d
                                    .decompressor
                                    .get_or_insert_with(|| {
                                        crate::sharding_compression::WorkerZstdDecompressor::new()
                                            .unwrap()
                                    })
                                    .decompress_to_buffer(&z, &mut dec_lit)
                                    .expect("literal_only after CDict must decode standalone!");
                                assert_eq!(n, 1024);
                                assert_eq!(dec_lit, lit_raw);
                            }
                            *leaf_slot.lock().unwrap() = Some(leaf);
                        });
                        let leaf = leaf_slot.into_inner().unwrap().unwrap();
                        let LeafPayload::BandRepRow {
                            dict_id,
                            is_rep,
                            fallback_bg,
                            color,
                            alpha,
                        } = &leaf
                        else {
                            panic!("expected BandRepRow leaf");
                        };
                        assert_eq!(*dict_id, 7);
                        assert!(fallback_bg.is_none());

                        let tw = rect.w as usize;
                        let th = rect.h as usize;
                        let mut out_px = vec![MaybeUninit::<Vec4u8>::uninit(); tw * th];
                        let dst_img = DisjointImageMut::from_slice(&mut out_px, tw);
                        // SAFETY: `dst_img` covers `tw x th` pixels.
                        let dst_view = unsafe { dst_img.tile_mut(0, 0, tw, th) };
                        let res = if has_alpha {
                            unfilter_band_reprow_leaf_with_dict::<true>(
                                arch::Tier::detect(),
                                false,
                                is_rep,
                                *fallback_bg,
                                Some((cli_dict.meta(), cli_dict.ddict())),
                                color,
                                alpha,
                                dst_view,
                                &mut dec_st,
                            )
                        } else {
                            unfilter_band_reprow_leaf_with_dict::<false>(
                                arch::Tier::detect(),
                                false,
                                is_rep,
                                *fallback_bg,
                                Some((cli_dict.meta(), cli_dict.ddict())),
                                color,
                                alpha,
                                dst_view,
                                &mut dec_st,
                            )
                        };
                        res.unwrap();
                        for ry in 0..th {
                            for rx in 0..tw {
                                // SAFETY: `unfilter_band_reprow_leaf_with_dict` initialized all pixels.
                                let got = unsafe { out_px[ry * tw + rx].assume_init() };
                                let off = ((rect.y as usize + ry) * w + rect.x as usize + rx) * 4;
                                let exp = Vec4u8(
                                    frame_px[off],
                                    frame_px[off + 1],
                                    frame_px[off + 2],
                                    if has_alpha { frame_px[off + 3] } else { 0xFF },
                                );
                                assert_eq!(
                                    got, exp,
                                    "mismatch fin={finalize} wan={wan_mode} fmt={format:?} rect={rect:?} ({rx},{ry})"
                                );
                            }
                        }
                    }
                }
                let _ = meta;
            }
        }
    }

    // End-to-end streaming multi-frame lifecycle:
    // Frame 0 (cold, builds rent) -> Frame 1 (triggers dict build + Define) ->
    // Frame 2 (dict hit + L2 cache hits) -> surface destroy (Retire while pinned by L2) ->
    // Frame 3 (other surface emits Retire; L2 hits on pinned dict still decode!) ->
    // cache reset (drops all dicts cleanly).
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut srv = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
    let mut cli = ClientTileCache::new();
    let mut shadow = ShadowBuffer::new();
    let mut canvas = vec![0u8; w * h * 4];
    let client = ClientId(1);
    let surf = WlSurfaceId(100);

    // Build larger frame (1024x1024 = 16 tiles) so Frame 0 accumulates >= 28 KiB rent and
    // Frame 1 hits fast-buy (>= 16 miss tiles)!
    let big_w = 1024usize;
    let big_h = 1024usize;
    let big_meta = BufferMetadata {
        width: big_w as i32,
        height: big_h as i32,
        stride: (big_w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let bf0 = make_synthetic_text_frame(big_w, big_h, bg, fg, 100, true, false);
    let bf1 = make_synthetic_text_frame(big_w, big_h, bg, fg, 101, true, false);
    let bf1_dict = make_synthetic_text_frame(big_w, big_h, bg, fg, 102, true, false);
    let bf2 = make_synthetic_text_frame(big_w, big_h, bg, fg, 100, true, false); // A-B-A hit!
    let mut big_canvas = vec![0u8; big_w * big_h * 4];

    let run_full = |px: &[u8],
                    s: WlSurfaceId,
                    sh: &mut ShadowBuffer,
                    srv: &mut ServerTileCache,
                    cli: &mut ClientTileCache,
                    comp: &mut ShardingCompressor,
                    decomp: &mut ShardingDecompressor,
                    dst: &mut [u8]| {
        let mut out_stream = None;
        let p = px.as_ptr();
        // SAFETY: `px` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, px.len()) };
        filter_and_compress_full_streaming(
            bp,
            client,
            s,
            big_meta,
            CompressionMode::Lossless,
            Some(sh),
            Some(srv),
            comp,
            |st| out_stream = Some(st),
        );
        let st = out_stream.unwrap();
        let ops = st.header.dict_ops.clone();
        let (tx, rx) = crossbeam_channel::unbounded();
        for t in st.tiles.iter() {
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let validated = ValidatedTileStream::new(CompressedTileStream {
            header: st.header,
            tiles: rx,
        })
        .unwrap();
        decompress_and_unfilter_streaming(validated, decomp, dst, Some(cli)).unwrap();
        assert_eq!(dst, px);
        ops
    };

    // Frame 0: cold, no dict yet, records rent.
    let ops0 = run_full(
        &bf0,
        surf,
        &mut shadow,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut big_canvas,
    );
    assert!(ops0.is_empty());
    assert_eq!(srv.band_dicts().active_count(), 0);
    assert_eq!(cli.band_dicts().active_count(), 0);

    // Frame 1: incremental full change -> clears Ski-Rental fast-buy and spawns
    // asynchronous background dict build without stalling Frame 1.
    let mut out_s1 = None;
    {
        let p = bf1.as_ptr();
        // SAFETY: `bf1` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, bf1.len()) };
        filter_and_compress_incremental_streaming(
            bp,
            client,
            surf,
            big_meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp,
            |st| out_s1 = Some(st),
        );
    }
    let st1 = out_s1.unwrap();
    assert!(
        st1.header.dict_ops.is_empty(),
        "Frame 1 must not stall to emit Define synchronously"
    );
    let (tx1, rx1) = crossbeam_channel::unbounded();
    for t in st1.tiles.iter() {
        tx1.send(Ok(t)).unwrap();
    }
    drop(tx1);
    let v1 = ValidatedTileStream::new(CompressedTileStream {
        header: st1.header,
        tiles: rx1,
    })
    .unwrap();
    decompress_and_unfilter_streaming(v1, &mut decomp, &mut big_canvas, Some(&mut cli)).unwrap();
    assert_eq!(big_canvas, bf1);

    // Wait for background dict build to finish; Frame 2 installs it and emits Define.
    srv.wait_for_pending_dict_build();
    let mut out_s2 = None;
    {
        let p = bf1_dict.as_ptr();
        // SAFETY: `bf1_dict` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, bf1_dict.len()) };
        filter_and_compress_incremental_streaming(
            bp,
            client,
            surf,
            big_meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp,
            |st| out_s2 = Some(st),
        );
    }
    let st2 = out_s2.unwrap();
    assert!(
        st2.header
            .dict_ops
            .iter()
            .any(|op| matches!(op, BandDictOp::Define { .. })),
        "expected BandDictOp::Define once background dict build completed"
    );
    let dict_id = srv.band_dicts().surface_dict_id(client, surf).unwrap();
    let (tx2, rx2) = crossbeam_channel::unbounded();
    for t in st2.tiles.iter() {
        tx2.send(Ok(t)).unwrap();
    }
    drop(tx2);
    let v2 = ValidatedTileStream::new(CompressedTileStream {
        header: st2.header,
        tiles: rx2,
    })
    .unwrap();
    decompress_and_unfilter_streaming(v2, &mut decomp, &mut big_canvas, Some(&mut cli)).unwrap();
    assert_eq!(big_canvas, bf1_dict);
    assert_eq!(srv.band_dicts().active_count(), 1);
    assert_eq!(cli.band_dicts().active_count(), 1);
    assert_eq!(
        srv.band_dicts().l2_refcount(dict_id),
        cli.band_dicts().l2_refcount(dict_id)
    );
    assert!(srv.band_dicts().l2_refcount(dict_id) > 0);

    // Retire `surf` while L2 slots still reference `dict_id`!
    srv.retire_surface_band_dict(client, surf);
    // Next frame on another surface carries `BandDictOp::Retire { dict_id }`,
    // while `bf1_dict` tiles pinned in L2 keep `dict_id` live on both server & client!
    let mut sh2 = ShadowBuffer::new();
    let ops_other = run_full(
        &bf2,
        WlSurfaceId(200),
        &mut sh2,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut big_canvas,
    );
    assert!(
        ops_other
            .iter()
            .any(|op| matches!(op, BandDictOp::Retire { dict_id: id } if *id == dict_id))
    );
    assert_eq!(srv.band_dicts().active_count(), 0);
    assert_eq!(cli.band_dicts().active_count(), 0);
    assert_eq!(srv.band_dicts().live_count(), 1);
    assert_eq!(cli.band_dicts().live_count(), 1);
    assert_eq!(
        srv.band_dicts().l2_refcount(dict_id),
        cli.band_dicts().l2_refcount(dict_id)
    );

    // Hit those pinned L2 slots (`bf1_dict`) on another surface even though `dict_id` is retired!
    let mut sh3 = ShadowBuffer::new();
    let _ = run_full(
        &bf1_dict,
        WlSurfaceId(201),
        &mut sh3,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut big_canvas,
    );
    assert_eq!(big_canvas, bf1_dict);

    // Reconnect reset wipes all dicts on both sides cleanly.
    srv.reset_for_peer();
    assert_eq!(srv.band_dicts().live_count(), 0);
    let _ = run_full(
        &bf0,
        WlSurfaceId(202),
        &mut sh3,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut big_canvas,
    );
    assert_eq!(cli.band_dicts().live_count(), 0);

    // Malformed truncated finalized dictionary rejected cleanly by `ClientBandDict::from_wire`.
    let bad_finalized = EncodedBytes::Uncompressed(vec![0x37, 0xA4, 0x30, 0xEC, 0x01, 0x02]);
    assert!(
        ClientBandDict::from_wire(
            BandDictMeta {
                dict_bg: [0, 0, 0],
                dict_pad_h: 16,
            },
            BandDictKind::FullDict,
            &bad_finalized,
        )
        .is_err()
    );
    let _ = (meta, &mut canvas);
}

#[test]
fn test_s3fifo_band_dict_lockstep_refcount_fuzz_miri_safe() {
    run_s3fifo_band_dict_lockstep_sequence(0xD1C7_53F1_F001_2345, 80);
}

fn run_s3fifo_band_dict_lockstep_sequence(seed: u64, steps: usize) {
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::AtomicU64;

    use crate::filtering::phase_a::BaseScanEntry;
    use crate::filtering::tile_cache::FramePut;
    use crate::filtering::tile_cache::TileCacheAction;
    use crate::filtering::tile_cache::pack_put_result_with_dict;
    use crate::filtering::tile_hash::RectScanMeta;
    use crate::filtering::tile_hash::TileHashResult;
    use crate::serialization::framing::AlphaChannel;
    use crate::serialization::framing::TilePayload;

    // Deterministic sequence exercising Define, LRU eviction at cap 16,
    // Retire while L2-pinned, S3-FIFO Small/Main evictions decrementing refcounts
    // in exact lockstep, cap-32 live-dict pressure, and reconnect resets.
    let cfg = TileCacheConfig::new(16 * 1024, 12).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);
    let client = ClientId(1);
    let meta = BandDictMeta {
        dict_bg: [30, 32, 36],
        dict_pad_h: 14,
    };

    let mut rng: u64 = seed | 1;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut live_ids: Vec<u32> = Vec::new();

    for step in 0..steps {
        let mut ops = Vec::new();
        let roll = next_u64() % 100;

        if roll < 5 && step > 0 {
            srv.reset_for_peer();
            live_ids.clear();
        } else if roll < 45 {
            let surf = WlSurfaceId(1 + (next_u64() % 24));
            let raw = vec![(step as u8).wrapping_mul(19).wrapping_add(1); 64];
            if let Ok(new_id) = srv
                .band_dicts_mut()
                .define_synthetic_for_test(client, surf, meta, raw, &mut ops)
            {
                live_ids.push(new_id);
            }
        } else if roll < 65 {
            let surf = WlSurfaceId(1 + (next_u64() % 24));
            srv.retire_surface_band_dict(client, surf);
            srv.band_dicts_mut().drain_pending_retires(&mut ops, 0);
        } else {
            srv.band_dicts_mut().drain_pending_retires(&mut ops, 0);
        }

        // Plan a synthetic 2-tile frame with cache hits & misses referencing active dicts.
        let n_tiles = 2usize;
        let mut entries = Vec::with_capacity(n_tiles);
        let mut scans = Vec::with_capacity(n_tiles);
        for t in 0..n_tiles {
            let r = TileRect {
                x: (t as u32) * 64,
                y: 0,
                w: 64,
                h: 64,
            };
            // Mix repeating and novel hashes so S3-FIFO hits, Small->Main promotions,
            // and evictions all occur regularly.
            let h_id = if next_u64() % 3 == 0 {
                next_u64() % 18
            } else {
                1000 + (step as u64) * 4 + (t as u64)
            };
            let mut hash = [0u8; 16];
            hash[..8].copy_from_slice(&h_id.to_le_bytes());
            hash[8..16].copy_from_slice(&h_id.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
            entries.push(BaseScanEntry::Strip1D {
                rect: r,
                slot_idx: t,
            });
            scans.push(TileHashResult {
                hash,
                meta: RectScanMeta::UNKNOWN,
            });
        }

        let plan = srv.plan_frame(&entries, None, &scans, false, CompressionMode::Lossless);
        cli.apply_header_ops(plan.reset_tile_cache, &ops).unwrap();

        // Choose an active dict (if any) for each Put tile.
        let active_surf = WlSurfaceId(1 + (next_u64() % 24));
        let chosen_dict = srv
            .band_dicts()
            .surface_dict_id(client, active_surf)
            .unwrap_or(0);
        let put_results: Vec<AtomicU64> = (0..n_tiles).map(|_| AtomicU64::new(0)).collect();
        let hit_refs: Vec<AtomicU32> = (0..n_tiles).map(|_| AtomicU32::new(0)).collect();
        let mut frame_puts: Vec<Option<FramePut>> = (0..n_tiles).map(|_| None).collect();

        for (tile_idx, &action) in plan.actions.iter().enumerate() {
            match action {
                TileCacheAction::Hit(hit_ref) => {
                    hit_refs[tile_idx].store(
                        hit_ref.to_u24().unwrap() + 1,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                },
                TileCacheAction::Put(put) => {
                    // Use deterministic variable payload sizes (~1.5..3 KiB) to trigger byte-budget evictions.
                    let color_len = 1500 + ((next_u64() as usize) % 1400);
                    let is_rep = vec![0u8; 8];
                    let payload = TilePayload::Leaf(LeafPayload::BandRepRow {
                        dict_id: chosen_dict,
                        is_rep,
                        fallback_bg: None,
                        color: EncodedBytes::Uncompressed(vec![0x11; color_len]),
                        alpha: AlphaChannel::Omitted,
                    });
                    let l2_bytes = payload.l2_cached_bytes();
                    put_results[tile_idx].store(
                        pack_put_result_with_dict(l2_bytes, 0, chosen_dict),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    frame_puts[tile_idx] = Some(FramePut {
                        put,
                        rect: plan.tile_rects[tile_idx],
                        payload,
                    });
                },
                TileCacheAction::Solid(_) | TileCacheAction::Uncached => {},
            }
        }

        srv.commit_frame(&plan, &put_results, false, CompressionMode::Lossless);
        cli.commit_frame_s3fifo(&hit_refs, frame_puts, false)
            .unwrap();

        // Assert exact lockstep between server and client dict tables + L2 refcounts!
        assert_eq!(
            srv.band_dicts().active_count(),
            cli.band_dicts().active_count(),
            "active_count mismatch at step {step}"
        );
        assert_eq!(
            srv.band_dicts().live_count(),
            cli.band_dicts().live_count(),
            "live_count mismatch at step {step}"
        );
        assert!(srv.band_dicts().active_count() <= MAX_SERVER_ACTIVE_BAND_DICTS);
        assert!(cli.band_dicts().live_count() <= MAX_CLIENT_LIVE_BAND_DICTS);
        for &id in &live_ids {
            assert_eq!(
                srv.band_dicts().l2_refcount(id),
                cli.band_dicts().l2_refcount(id),
                "l2_refcount mismatch for dict_id={id} at step {step}"
            );
        }
    }

    // Final reset drains all live dicts cleanly.
    srv.reset_for_peer();
    cli.clear();
    assert_eq!(srv.band_dicts().live_count(), 0);
    assert_eq!(cli.band_dicts().live_count(), 0);
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(32))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn proptest_s3fifo_band_dict_lockstep_refcounts(seed in proptest::prelude::any::<u64>()) {
        run_s3fifo_band_dict_lockstep_sequence(seed, 60);
    }
}

#[test]
fn test_hash_ink_bytes_all_lengths_and_sensitivity_miri_safe() {
    let mut buf = [0u8; 160];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = ((i * 37 + 17) & 0xFF) as u8;
    }

    let lengths: &[usize] = if cfg!(miri) {
        &[0, 1, 3, 4, 8, 15, 16, 17, 31, 32, 33, 48, 49, 64, 144]
    } else {
        &[
            0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 24, 31, 32, 33, 39, 45, 48, 49, 54, 63, 64, 72, 96,
            144, 160,
        ]
    };

    for &len in lengths {
        let slice = &buf[..len];
        let h = hash_ink_bytes(slice);
        assert_eq!(h, hash_ink_bytes(slice), "non-deterministic hash len={len}");
        let hw = hash_ink_bytes_wyhash(slice);
        assert_eq!(hw, hash_ink_bytes_wyhash(slice));

        // Flipping any byte position must perturb the hash (verifies no skipped middle/tail bytes).
        let check_positions: Vec<usize> = if len <= 16 || !cfg!(miri) {
            (0..len).collect()
        } else {
            [0, 1, 15, 16, 17, len / 2, len - 17, len - 16, len - 1]
                .into_iter()
                .filter(|&p| p < len)
                .collect()
        };
        let mut mutated = slice.to_vec();
        for pos in check_positions {
            mutated[pos] ^= 0x80;
            assert_ne!(
                hash_ink_bytes(&mutated),
                h,
                "hash_ink_bytes ignored byte at pos={pos} (len={len})"
            );
            assert_ne!(
                hash_ink_bytes_wyhash(&mutated),
                hw,
                "hash_ink_bytes_wyhash ignored byte at pos={pos} (len={len})"
            );
            mutated[pos] ^= 0x80;
        }
    }

    // Distinct lengths of all-zero buffers must hash distinctly.
    let zeros = [0u8; 64];
    assert_ne!(hash_ink_bytes(&zeros[..15]), hash_ink_bytes(&zeros[..16]));
    assert_ne!(hash_ink_bytes(&zeros[..32]), hash_ink_bytes(&zeros[..48]));
}

#[test]
fn test_malformed_dict_xsplit_and_compact_tilerect_wire_miri_safe() {
    use crate::filtering::ValidatedTileStream;
    use crate::serialization::framing::AlphaChannel;
    use crate::serialization::framing::COMPACT_TILE_RECT_MAX_DIM;
    use crate::serialization::framing::CachePut;
    use crate::serialization::framing::CompressedTile;
    use crate::serialization::framing::CompressedTileStream;
    use crate::serialization::framing::Framed;
    use crate::serialization::framing::RawBufferHeader;
    use crate::serialization::framing::TilePayload;

    let meta = BandDictMeta {
        dict_bg: [30, 32, 36],
        dict_pad_h: 16,
    };
    let ddict = ZstdDDict::new(&[0x42u8; 64], BandDictKind::RawContent).unwrap();
    let tier = arch::Tier::detect();
    let mut dec_st = DecompressorWorkerState::new(0).unwrap();

    // 1. Dict-backed BandRepRow with fallback_bg.is_some() rejected by decoder.
    let mut dst_buf = vec![MaybeUninit::<Vec4u8>::uninit(); 64 * 52];
    let dst_img = DisjointImageMut::from_slice(&mut dst_buf, 64);
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            tier,
            false,
            &[0u8; 7],
            Some([1, 2, 3]),
            Some((meta, &ddict)),
            &EncodedBytes::Uncompressed(vec![0u8; 1 + 52 * 64 * 3]),
            &AlphaChannel::Omitted,
            // SAFETY: `dst_img` covers 64x52 pixels.
            unsafe { dst_img.tile_mut(0, 0, 64, 52) },
            &mut dec_st,
        )
        .is_err()
    );

    // 2. Corrupt x_split values on a dict-mode BigRow (bh = 52 > 48, tw = 80):
    //    valid sx range is 32..=48 (0 = unsplit). Reject sx=1, sx=31, sx=49, sx=80, sx=255.
    let mut dst80 = vec![MaybeUninit::<Vec4u8>::uninit(); 80 * 52];
    let dst80_img = DisjointImageMut::from_slice(&mut dst80, 80);
    for bad_sx in [1u8, 31, 49, 80, 255] {
        let mut bad_stream = vec![bad_sx];
        bad_stream.extend_from_slice(&[0u8; 14]);
        assert!(
            unfilter_band_reprow_leaf_with_dict::<false>(
                tier,
                false,
                &[0u8; 7],
                None,
                Some((meta, &ddict)),
                &EncodedBytes::Uncompressed(bad_stream),
                &AlphaChannel::Omitted,
                // SAFETY: `dst80_img` covers 80x52 pixels.
                unsafe { dst80_img.tile_mut(0, 0, 80, 52) },
                &mut dec_st,
            )
            .is_err(),
            "expected bad x_split={bad_sx} to fail"
        );
    }

    // 3. Narrow tile (tw = 48 < 2 * BAND_REPROW_X_SPLIT_MIN_SIDE = 64) with non-zero x_split rejected.
    let mut dst48 = vec![MaybeUninit::<Vec4u8>::uninit(); 48 * 52];
    let dst48_img = DisjointImageMut::from_slice(&mut dst48, 48);
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            tier,
            false,
            &[0u8; 7],
            None,
            Some((meta, &ddict)),
            &EncodedBytes::Uncompressed(vec![32u8; 64]),
            &AlphaChannel::Omitted,
            // SAFETY: `dst48_img` covers 48x52 pixels.
            unsafe { dst48_img.tile_mut(0, 0, 48, 52) },
            &mut dec_st,
        )
        .is_err()
    );

    // 4. Valid sx = 32 on 80x52 BigRow, but corrupt sub_is_rep (bit 0 set) or trailing extra bytes.
    let mut bad_sub_bit0 = vec![32u8];
    bad_sub_bit0.extend_from_slice(&[0x01, 0, 0, 0, 0, 0, 0]);
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            tier,
            false,
            &[0u8; 7],
            None,
            Some((meta, &ddict)),
            &EncodedBytes::Uncompressed(bad_sub_bit0),
            &AlphaChannel::Omitted,
            // SAFETY: `dst80_img` covers 80x52 pixels.
            unsafe { dst80_img.tile_mut(0, 0, 80, 52) },
            &mut dec_st,
        )
        .is_err()
    );
    let mut trailing_unsplit = vec![0u8; 1 + 52 * 80 * 3 + 1];
    trailing_unsplit[0] = 0;
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            tier,
            false,
            &[0u8; 7],
            None,
            Some((meta, &ddict)),
            &EncodedBytes::Uncompressed(trailing_unsplit),
            &AlphaChannel::Omitted,
            // SAFETY: `dst80_img` covers 80x52 pixels.
            unsafe { dst80_img.tile_mut(0, 0, 80, 52) },
            &mut dec_st,
        )
        .is_err()
    );

    // 5. Unknown / retired dict_id rejected cleanly in BOTH normal decode AND puts_only cache commit.
    let rect8 = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let mut cli = ClientTileCache::new();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let make_unknown_stream = |with_put: bool| {
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx.send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: with_put.then_some(CachePut::small(0)),
            payload: TilePayload::Leaf(LeafPayload::BandRepRow {
                dict_id: 777,
                is_rep: vec![0x00],
                fallback_bg: None,
                color: EncodedBytes::Uncompressed(vec![0xFF]),
                alpha: AlphaChannel::Omitted,
            }),
        }))
        .unwrap();
        ValidatedTileStream::new(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: ClientId(1),
                surface: WlSurfaceId(1),
                metadata: BufferMetadata {
                    width: 8,
                    height: 8,
                    stride: 32,
                    format: BufferFormat::Xrgb8888,
                },
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![rect8],
            },
            tiles: rx,
        })
        .unwrap()
    };
    let mut out_canvas = vec![0u8; 8 * 8 * 4];
    assert!(
        crate::filtering::decompress_and_unfilter_streaming_with_stride(
            make_unknown_stream(false),
            &mut decomp,
            &mut out_canvas,
            32,
            Some(&mut cli),
        )
        .is_err()
    );
    assert!(
        crate::filtering::decompress_cache_puts_only(
            make_unknown_stream(true),
            &mut decomp,
            &mut cli,
        )
        .is_err()
    );

    // 6. Compact (<= 65536) vs wide (> 65536) TileRect framing roundtrip + bad dict_ops header count.
    assert!(TileRect::uses_compact_wire(
        COMPACT_TILE_RECT_MAX_DIM,
        COMPACT_TILE_RECT_MAX_DIM
    ));
    assert!(!TileRect::uses_compact_wire(
        COMPACT_TILE_RECT_MAX_DIM + 1,
        256
    ));
    let wide_hdr = RawBufferHeader {
        frame_seq: 1,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: (COMPACT_TILE_RECT_MAX_DIM + 256) as i32,
            height: 64,
            stride: ((COMPACT_TILE_RECT_MAX_DIM + 256) * 4) as i32,
            format: BufferFormat::Xrgb8888,
        },
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![TileRect {
            x: COMPACT_TILE_RECT_MAX_DIM,
            y: 0,
            w: 256,
            h: 64,
        }],
    };
    let mut wide_wire = Vec::new();
    wide_hdr.framed_write(&mut wide_wire).unwrap();
    let decoded_wide = RawBufferHeader::framed_read(&mut wide_wire.as_slice()).unwrap();
    assert_eq!(decoded_wide, wide_hdr);

    // RawBufferHeader with HEADER_FLAG_BAND_DICT_OPS set but count == 0 or > MAX rejected on read.
    let mut hdr_zero_ops = Vec::new();
    let base_hdr = RawBufferHeader {
        frame_seq: 2,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: 64,
            height: 64,
            stride: 256,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: vec![BandDictOp::Retire { dict_id: 1 }],
        cache_seq: 0,
        tile_rects: vec![TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        }],
    };
    base_hdr.framed_write(&mut hdr_zero_ops).unwrap();
    hdr_zero_ops[42] = 0;
    assert!(RawBufferHeader::framed_read(&mut hdr_zero_ops.as_slice()).is_err());
    hdr_zero_ops[42] = (MAX_HEADER_BAND_DICT_OPS + 1) as u8;
    assert!(RawBufferHeader::framed_read(&mut hdr_zero_ops.as_slice()).is_err());
}

#[test]
fn test_async_dict_build_cancel_and_cross_tile_gate_miri_safe() {
    // 1. Cross-tile reuse pre-publish gate rejects frames whose seed tiles have
    //    disjoint per-tile colors/ink columns (0% cross-tile column overlap).
    //    Use compact 64x48 views so Miri verifies all unsafe loops in milliseconds.
    let bg = [30, 32, 36];
    let tile_w = 64usize;
    let tile_h = 48usize;
    let tiles_px: Vec<Vec<u8>> = (0..4usize)
        .map(|tile_idx| {
            let fg = [
                (60 + tile_idx * 45) as u8,
                (110 + tile_idx * 35) as u8,
                (210 - tile_idx * 40) as u8,
            ];
            make_synthetic_text_frame(tile_w, tile_h, bg, fg, (tile_idx as u32) * 17, false, false)
        })
        .collect();
    let ptrs: Vec<*const Vec4u8> = tiles_px
        .iter()
        .map(|v| v.as_ptr().cast::<Vec4u8>())
        .collect();
    let views: Vec<(ImagePointer<'_, Vec4u8>, TileRect, u16)> = ptrs
        .iter()
        .enumerate()
        .map(|(i, p)| {
            // SAFETY: Each `tiles_px[i]` outlives `views` and has `tile_w * tile_h` pixels.
            let aos = unsafe { BufferPointer::new(p, tile_w * tile_h) };
            (
                ImagePointer::new(aos, tile_w, tile_h, tile_w),
                TileRect {
                    x: 0,
                    y: 0,
                    w: tile_w as u32,
                    h: tile_h as u32,
                },
                i as u16,
            )
        })
        .collect();
    assert!(
        build_raw_band_dict_from_views_with(
            crate::filtering::arch::ScalarKernel,
            &views,
            32 * 1024,
            None,
        )
        .is_none(),
        "0% cross-tile column reuse must be rejected by pre-publish gate"
    );

    // 2. Async build lifecycle: retire_surface while in flight cancels/discards
    //    without emitting Define, and clear()/Drop join cleanly without leaks.
    //    325x304 yields the minimal 2x2 grid (`256+69` x `256+48` = 4 seed tiles,
    //    with odd-tail width 69 = 4*16 + 5). Under Miri, tile a 36-row synthetic
    //    strip vertically to avoid 97k per-pixel synthesis iterations.
    let (w, h) = (325usize, 304usize);
    let text_px = if cfg!(miri) {
        let strip_h = 36usize;
        let strip = make_synthetic_text_frame(w, strip_h, bg, [224, 224, 218], 7, false, false);
        let mut full = vec![0u8; w * h * 4];
        let row_bytes = w * 4;
        for y in 0..h {
            let src_y = y % strip_h;
            full[y * row_bytes..(y + 1) * row_bytes]
                .copy_from_slice(&strip[src_y * row_bytes..(src_y + 1) * row_bytes]);
        }
        full
    } else {
        make_synthetic_text_frame(w, h, bg, [224, 224, 218], 7, false, false)
    };
    let tp = text_px.as_ptr().cast::<Vec4u8>();
    // SAFETY: `text_px` has exact length `w * h * 4`.
    let taos = unsafe { BufferPointer::new(&tp, w * h) };
    let timg = ImagePointer::new(taos, w, h, w);

    let client = ClientId(1);
    let s1 = WlSurfaceId(10);
    let mut table = ServerBandDictTable::new();
    table.record_band_reprow_rent(client, s1, SKI_RENTAL_BUY_BYTES);
    table.record_band_reprow_rent(client, s1, SKI_RENTAL_BUY_BYTES);
    let mut ops = Vec::new();
    let d0 = table.prepare_surface_dict_for_frame(
        client,
        s1,
        SKI_RENTAL_FAST_BUY_MIN_PIXELS,
        Some(timg),
        arch::Tier::detect(),
        &mut ops,
    );
    assert!(d0.is_none());
    assert!(ops.is_empty());
    table.maybe_start_async_dict_build(
        client,
        s1,
        SKI_RENTAL_FAST_BUY_MIN_PIXELS,
        timg,
        arch::Tier::detect(),
        None,
    );
    assert!(table.has_pending_build());

    // Retire surface while build is in flight, wait, and verify Define is suppressed.
    table.retire_surface(client, s1);
    table.wait_for_pending_dict_build();
    let s2 = WlSurfaceId(11);
    let _ = table.prepare_surface_dict_for_frame(
        client,
        s2,
        65_536,
        Some(timg),
        arch::Tier::detect(),
        &mut ops,
    );
    assert!(
        ops.is_empty(),
        "retired surface's in-flight build must not emit BandDictOp::Define"
    );
    assert_eq!(table.active_count(), 0);

    // Trigger another build on `s2` and clear immediately (verifies clear/Drop join).
    table.record_band_reprow_rent(client, s2, SKI_RENTAL_BUY_BYTES);
    table.record_band_reprow_rent(client, s2, SKI_RENTAL_BUY_BYTES);
    table.maybe_start_async_dict_build(
        client,
        s2,
        SKI_RENTAL_FAST_BUY_MIN_PIXELS,
        timg,
        arch::Tier::detect(),
        None,
    );
    assert!(table.has_pending_build());
    table.clear();
    assert!(!table.has_pending_build());
    assert_eq!(table.active_count(), 0);

    // 3. Verify zero-miss L2 cache-hit frames defer BandDictOp::Define until a
    //    frame with uncached pixels arrives (using a synthetic ReadyBandDict so
    //    Miri verifies the state machine without duplicating a full build).
    let raw_synth = vec![0x5Au8; BAND_DICT_MIN_RAW_BYTES];
    let meta = BandDictMeta {
        dict_bg: bg,
        dict_pad_h: 16,
    };
    let lan_cdict = ZstdCDict::new_lan(&raw_synth, BandDictKind::RawContent).unwrap();
    table.record_band_reprow_rent(client, s2, SKI_RENTAL_BUY_BYTES);
    table.ready_build = Some(CompletedDictBuild {
        key: (client, s2),
        cancelled: false,
        ready: Some(ReadyBandDict {
            meta,
            kind: BandDictKind::RawContent,
            raw_dict: raw_synth.clone(),
            lan_cdict,
            wire_data: EncodedBytes::Uncompressed(raw_synth),
            col_hash_set: InkColHashSet::from_hashes(&[0xDEAD_BEEF_u64]),
            sample_hashes: vec![0xDEAD_BEEF_u64].into_boxed_slice(),
        }),
    });
    let d_zero = table.prepare_surface_dict_for_frame(
        client,
        s2,
        0,
        Some(timg),
        arch::Tier::detect(),
        &mut ops,
    );
    assert!(d_zero.is_none());
    assert!(
        ops.is_empty(),
        "zero-miss L2 cache-hit frame must defer BandDictOp::Define"
    );
    // Even though `col_hash_set` does not match `timg`, a freshly installed
    // dictionary must NOT be detached on the exact frame it emits Define.
    let d_miss = table.prepare_surface_dict_for_frame(
        client,
        s2,
        TAB_SWITCH_MIN_MISS_PIXELS,
        Some(timg),
        arch::Tier::detect(),
        &mut ops,
    );
    assert!(
        d_miss.is_some(),
        "freshly installed dict must not detach on its Define frame"
    );
    assert_eq!(ops.len(), 1);
    table.clear();
    assert_eq!(table.active_count(), 0);
}

/// Synthesizes a frame with custom font metrics (`row_pitch`, `glyph_h`,
/// `cell_w`) so dual-font same-background panes have distinct ink-column
/// signatures.
fn make_synthetic_font_frame(
    w: usize,
    h: usize,
    bg: [u8; 3],
    fg: [u8; 3],
    seed: u32,
    row_pitch: usize,
    glyph_h: usize,
    cell_w: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    let bg_px = [bg[0], bg[1], bg[2], 0xFF];
    for (y, row) in out.chunks_exact_mut(w * 4).enumerate() {
        let local_y = y % row_pitch;
        let (pixels, _) = row.as_chunks_mut::<4>();
        if local_y < 2 || local_y >= 2 + glyph_h {
            pixels.fill(bg_px);
            continue;
        }
        let line_idx = (y / row_pitch) as u32;
        for (x, px) in pixels.iter_mut().enumerate() {
            let mut rgb = bg;
            let col_in_cell = x % cell_w;
            let cell_idx = (x / cell_w) as u32;
            let glyph_id = (line_idx
                .wrapping_mul(37)
                .wrapping_add(cell_idx.wrapping_mul(19))
                .wrapping_add(seed))
                % 29;
            if glyph_id < 24 && col_in_cell >= 1 && col_in_cell + 2 < cell_w {
                let gy = (local_y - 2) as u32;
                let gx = (col_in_cell - 1) as u32;
                let bit = ((glyph_id.wrapping_mul(2246822519) >> ((gy * 5 + gx) & 23)) & 3) != 0
                    && (gx == 0
                        || gy == 0
                        || gy == glyph_h as u32 - 1
                        || (gx * 3 + gy + glyph_id).is_multiple_of(3));
                if bit {
                    let tint_idx = (line_idx.wrapping_mul(11).wrapping_add(cell_idx)) & 63;
                    let fg_tint = [
                        fg[0].wrapping_sub(((tint_idx & 7) * 12) as u8),
                        fg[1].wrapping_sub((((tint_idx >> 3) & 7) * 10) as u8),
                        fg[2].wrapping_sub((((tint_idx ^ (tint_idx >> 3)) & 7) * 8) as u8),
                    ];
                    let shade = match (gx % 3, gy % 2) {
                        (0, 0) => 168u16,
                        (0, _) => 192u16,
                        (1, 0) => 212u16,
                        (1, _) => 228u16,
                        (_, 0) => 242u16,
                        (_, _) => 255u16,
                    };
                    let inv = 255 - shade;
                    rgb = [
                        ((u16::from(fg_tint[0]) * shade + u16::from(bg[0]) * inv) / 255) as u8,
                        ((u16::from(fg_tint[1]) * shade + u16::from(bg[1]) * inv) / 255) as u8,
                        ((u16::from(fg_tint[2]) * shade + u16::from(bg[2]) * inv) / 255) as u8,
                    ];
                }
            }
            *px = [rgb[0], rgb[1], rgb[2], 0xFF];
        }
    }
    out
}

#[test]
fn test_facility_location_evicts_redundant_dict_over_unique_miri_safe() {
    let mut table = ServerBandDictTable::new();
    table.set_max_active_dicts(4);
    let client = ClientId(1);
    let dark_meta = BandDictMeta {
        dict_bg: [30, 30, 34],
        dict_pad_h: 12,
    };
    let light_meta = BandDictMeta {
        dict_bg: [248, 248, 248],
        dict_pad_h: 14,
    };
    let mut ops = Vec::new();

    // Surface 1: unique light theme (`d_unique`).
    let d_unique = table
        .define_synthetic_with_overlaps_for_test(
            client,
            WlSurfaceId(1),
            light_meta,
            vec![0x11; 64],
            &[],
            &mut ops,
        )
        .unwrap();
    // Surfaces 2, 3, 4: three heavily overlapping dark IDE tabs (0.85 mutual coverage).
    let d_dark1 = table
        .define_synthetic_with_overlaps_for_test(
            client,
            WlSurfaceId(2),
            dark_meta,
            vec![0x22; 64],
            &[],
            &mut ops,
        )
        .unwrap();
    let d_dark2 = table
        .define_synthetic_with_overlaps_for_test(
            client,
            WlSurfaceId(3),
            dark_meta,
            vec![0x33; 64],
            &[(d_dark1, 0.85)],
            &mut ops,
        )
        .unwrap();
    let d_dark3 = table
        .define_synthetic_with_overlaps_for_test(
            client,
            WlSurfaceId(4),
            dark_meta,
            vec![0x44; 64],
            &[(d_dark1, 0.85), (d_dark2, 0.85)],
            &mut ops,
        )
        .unwrap();

    // Touch the dark tabs so `d_unique` is strictly the oldest (LRU would evict `d_unique`!).
    table.touch_surface_for_test(client, WlSurfaceId(2));
    table.touch_surface_for_test(client, WlSurfaceId(3));
    table.touch_surface_for_test(client, WlSurfaceId(4));

    ops.clear();
    // Surface 5 arrives with a new distinct theme -> must evict one of the
    // redundant dark dicts, NOT `d_unique`.
    let d_new = table
        .define_synthetic_with_overlaps_for_test(
            client,
            WlSurfaceId(5),
            BandDictMeta {
                dict_bg: [16, 42, 24],
                dict_pad_h: 16,
            },
            vec![0x55; 64],
            &[],
            &mut ops,
        )
        .unwrap();
    assert_eq!(table.active_count(), 4);
    assert_eq!(
        table.surface_dict_id(client, WlSurfaceId(1)),
        Some(d_unique)
    );
    assert_eq!(table.surface_dict_id(client, WlSurfaceId(5)), Some(d_new));
    let retired: Vec<u32> = ops
        .iter()
        .filter_map(|op| match op {
            BandDictOp::Retire { dict_id } => Some(*dict_id),
            BandDictOp::Define { .. } => None,
        })
        .collect();
    assert_eq!(retired.len(), 1);
    assert!(
        [d_dark1, d_dark2, d_dark3].contains(&retired[0]),
        "Facility-Location must evict a redundant dark dict, got {retired:?} (unique={d_unique})"
    );
}

#[test]
fn test_pool_probe_and_tile_dict_selection_miri_safe() {
    // Verify `InkColHashSet`, `sample_surface_ink_cols`, `score_sampled_cols_against_pool`,
    // and `select_best_pool_dict_for_tile` under Stacked + Tree Borrows Miri.
    // Under Miri, 69x54 (`4*16 + 5` odd-tail AVX-512 width, `3726 >= 2048` SEL_S8
    // min pixels, 2+ bands for both 18px and 24px pitches) exercises every SIMD
    // and probing path in ~65s instead of ~3m.
    let (w, h) = if cfg!(miri) { (69, 54) } else { (512, 512) };
    let dark_bg = [30, 30, 34];
    let light_bg = [248, 248, 248];
    let dark_px = make_synthetic_text_frame(w, h, dark_bg, [220, 220, 215], 1, false, false);
    let light_px = make_synthetic_text_frame(w, h, light_bg, [24, 24, 30], 11, false, false);
    let dark_alt_px = make_synthetic_font_frame(w, h, dark_bg, [180, 235, 190], 41, 24, 16, 11);

    let build_one = |px: &[u8], dict_id: u32| -> Arc<ServerBandDict> {
        let p = px.as_ptr().cast::<Vec4u8>();
        // SAFETY: `px` has exact length `w * h * 4`.
        let aos = unsafe { BufferPointer::new(&p, w * h) };
        let img = ImagePointer::new(aos, w, h, w);
        let tile = TileRect {
            x: 0,
            y: 0,
            w: w.min(TILE_W) as u32,
            h: h.min(TILE_H) as u32,
        };
        let mut tiles = vec![tile; BAND_DICT_MIN_SEED_TILES];
        if w > TILE_W && h > TILE_H {
            tiles = vec![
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
        }
        let cap = if cfg!(miri) {
            32 * 1024
        } else {
            BAND_DICT_TARGET_BYTES
        };
        let seed_views: Vec<(ImagePointer<'_, Vec4u8>, TileRect, u16)> = tiles
            .into_iter()
            .map(|r| (img, r, (r.y / TILE_H as u32) as u16))
            .collect();
        let built = build_raw_band_dict_from_views_with(
            crate::filtering::arch::ScalarKernel,
            &seed_views,
            cap,
            None,
        )
        .expect("synthetic frame must build dict");
        Arc::new(
            ServerBandDict::new_with_signatures(
                dict_id,
                built.meta,
                BandDictKind::RawContent,
                built.raw_dict,
                built.col_hash_set,
                built.sample_hashes,
            )
            .unwrap(),
        )
    };

    let d_dark = build_one(&dark_px, 1);
    let d_light = build_one(&light_px, 2);
    let d_dark_alt = build_one(&dark_alt_px, 3);
    assert!(d_dark.has_signatures());
    assert!(d_dark.coverage_by(&d_dark) > 0.99);
    assert_eq!(d_dark.coverage_by(&d_light), 0.0);

    let pool = vec![
        Arc::clone(&d_dark),
        Arc::clone(&d_light),
        Arc::clone(&d_dark_alt),
    ];

    // Helper to compute rep_words via scalar `rows_eq_rgb_fast` and probe tile dict.
    let probe_tile = |px: &[u8], primary: &ServerBandDict| -> Option<u32> {
        let tw = w.min(TILE_W);
        let th = h.min(TILE_H);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: tw as u32,
            h: th as u32,
        };
        let p = px.as_ptr().cast::<Vec4u8>();
        // SAFETY: `px` has exact length `w * h * 4`.
        let aos = unsafe { BufferPointer::new(&p, w * h) };
        let img = ImagePointer::new(aos, w, h, w);
        let mut rep_words = [0u64; 4];
        for ry in 1..th {
            // SAFETY: `rect` covers `0..tw x 0..th` inside `img`.
            if unsafe { rows_eq_rgb_fast(img.row_ptr(ry), img.row_ptr(ry - 1), tw) } {
                rep_words[ry >> 6] |= 1u64 << (ry & 63);
            }
        }
        select_best_pool_dict_for_tile(img, rect, rep_words, primary, &pool)
            .map(ServerBandDict::dict_id)
    };

    // Light tile under dark primary -> switches to `d_light`.
    assert_eq!(probe_tile(&light_px, &d_dark), Some(2));
    // Same-bg alternate-font tile under dark primary -> switches to `d_dark_alt`.
    assert_eq!(probe_tile(&dark_alt_px, &d_dark), Some(3));
    // Matching dark tile under dark primary -> keeps primary (`None`).
    assert_eq!(probe_tile(&dark_px, &d_dark), None);

    // Surface probe on `light_px` finds high overlap with `d_light`, zero with `d_dark`.
    let lp = light_px.as_ptr().cast::<Vec4u8>();
    // SAFETY: `light_px` has exact length `w * h * 4`.
    let laos = unsafe { BufferPointer::new(&lp, w * h) };
    let limg = ImagePointer::new(laos, w, h, w);
    let cols = sample_surface_ink_cols(limg, arch::Tier::detect());
    assert!(cols.len() >= PROBE_MIN_COLS);
    let mut scores = [(0u32, 0.0f32, None); MAX_SERVER_ACTIVE_BAND_DICTS];
    let (n, union_cov) = score_sampled_cols_against_pool(
        limg,
        &cols,
        &[d_dark.as_ref(), d_light.as_ref(), d_dark_alt.as_ref()],
        &mut scores,
    );
    assert_eq!(n, 3);
    assert!(union_cov >= POOL_REUSE_OVERLAP_MIN);
    assert!(scores[0].1 < TAB_SWITCH_DRIFT_OVERLAP_MAX);
    assert!(scores[1].1 >= POOL_REUSE_OVERLAP_MIN);

    // Fast Tier-1 drift sampler confirms `d_light` directly and rejects `d_dark`
    // (guaranteeing immediate Tier-2 escalation on tab switches).
    let (fast_cols, hit_tile) = sample_surface_ink_cols_with_mode(
        limg,
        arch::Tier::detect(),
        SurfaceSampleMode::FastAttached { hint: None },
    );
    assert!(fast_cols.len() >= FAST_ATTACH_MIN_COLS);
    assert!(hit_tile.is_some());
    let _ = score_sampled_cols_against_pool(limg, &fast_cols, &[d_light.as_ref()], &mut scores);
    assert!(scores[0].1 >= FAST_ATTACH_CONFIRM_OVERLAP_MIN);
    let _ = score_sampled_cols_against_pool(limg, &fast_cols, &[d_dark.as_ref()], &mut scores);
    assert!(scores[0].1 < FAST_ATTACH_CONFIRM_OVERLAP_MIN);

    // Unattached Tier-1 pool probe (`FastPool`, `is_sel_s8_text`-gated) also
    // hits `d_light` directly for fast-accept without requiring Tier-2 scan
    // (1-tile Miri image caps at 4 cols/tile; 4-tile native image yields 12).
    let (pool_cols, pool_hit) =
        sample_surface_ink_cols_with_mode(limg, arch::Tier::detect(), SurfaceSampleMode::FastPool);
    let min_pool_cols = if cfg!(miri) {
        4
    } else {
        FAST_POOL_DECISIVE_COLS
    };
    assert!(pool_cols.len() >= min_pool_cols);
    assert!(pool_hit.is_some());
    let _ = score_sampled_cols_against_pool(limg, &pool_cols, &[d_light.as_ref()], &mut scores);
    assert!(scores[0].1 >= FAST_POOL_ACCEPT_OVERLAP_MIN);
    let _ = score_sampled_cols_against_pool(limg, &pool_cols, &[d_dark.as_ref()], &mut scores);
    assert!(scores[0].1 < TAB_SWITCH_DRIFT_OVERLAP_MAX);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dedicated_dict_cctx_stateless_isolation() {
    let w = 512usize;
    let h = 512usize;
    let bg = [30, 32, 36];
    let fg = [224, 224, 218];
    let frame_px = make_synthetic_text_frame(w, h, bg, fg, 19, false, false);
    let p = frame_px.as_ptr().cast::<Vec4u8>();
    // SAFETY: `frame_px` has exact length `w * h * 4`.
    let aos = unsafe { BufferPointer::new(&p, w * h) };
    let img = ImagePointer::new(aos, w, h, w);
    let built =
        build_surface_band_dict(img, arch::Tier::detect(), BAND_DICT_TARGET_BYTES, true).unwrap();
    let srv_dict = ServerBandDict::new_with_signatures(
        1,
        built.meta,
        built.kind,
        built.raw_dict.clone(),
        built.col_hash_set,
        built.sample_hashes,
    )
    .unwrap();
    let cli_dict =
        ClientBandDict::from_wire(built.meta, built.kind, &compress_wire_dict(&built.raw_dict))
            .unwrap();

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let sample_aos: Vec<u8> = (0..(16 * 1024))
        .map(|i| ((i * 37) ^ (i >> 3)) as u8)
        .collect();
    let sample_brep: Vec<u8> = (0..(8 * 1024)).map(|i| ((i * 13) & 0xFF) as u8).collect();

    // Alternate AoS (-2), literal-only, dict-mode (LAN & WAN), and stateless BandRepRow
    // on the same single worker to ensure zero CCtx parameter/workspace cross-talk.
    comp.pool.execute(1, |st| {
        let mut dec_st = DecompressorWorkerState::new(0).unwrap();
        let dec = dec_st.decompressor.get_or_insert_with(|| {
            crate::sharding_compression::WorkerZstdDecompressor::new().unwrap()
        });
        let mut out = vec![0u8; 32 * 1024];

        for iter in 0..4usize {
            // 1. AoS fast (-2)
            st.filt_bgr[..sample_aos.len()].copy_from_slice(&sample_aos);
            let enc_aos = st.compress_aos_bgr(sample_aos.len(), false);
            if let EncodedBytes::Zstd(z) = &enc_aos {
                let n = dec.decompress_to_buffer(z, &mut out).unwrap();
                assert_eq!(&out[..n], &sample_aos[..]);
            }

            // 2. Literal-only Huffman
            st.filt_bgr[..sample_aos.len()].copy_from_slice(&sample_aos);
            let enc_lit = st.compress_aos_bgr(sample_aos.len(), true);
            if let EncodedBytes::Zstd(z) = &enc_lit {
                let n = dec.decompress_to_buffer(z, &mut out).unwrap();
                assert_eq!(&out[..n], &sample_aos[..]);
            }

            // 3. Dict-mode (alternating LAN fast h15 m7 and WAN lazy h17 s4)
            let wan = (iter & 1) == 1;
            st.filt_bgr[..sample_brep.len()].copy_from_slice(&sample_brep);
            let enc_dict =
                st.compress_band_reprow_with_dict(sample_brep.len(), srv_dict.cdict_for_mode(wan));
            if let EncodedBytes::Zstd(z) = &enc_dict {
                let n = dec
                    .decompress_to_buffer_with_ddict(z, &mut out, cli_dict.ddict())
                    .unwrap();
                assert_eq!(&out[..n], &sample_brep[..]);
            }

            // 4. Stateless BandRepRow (alternating L1 and FastLink L-5 NoHuf)
            st.filt_bgr[..sample_brep.len()].copy_from_slice(&sample_brep);
            let enc_st = st.compress_band_reprow_bgr(sample_brep.len(), wan);
            if let EncodedBytes::Zstd(z) = &enc_st {
                let n = dec.decompress_to_buffer(z, &mut out).unwrap();
                assert_eq!(&out[..n], &sample_brep[..]);
            }
        }
    });
    let _ = &mut decomp;
}

#[test]
fn test_owned_seed_tiles_contiguous_snapshot_and_cross_row_gate_miri_safe() {
    let bg = [30, 32, 36];
    let fg = [224, 224, 218];

    // 1. Exercise parallel disjoint writes through `DisjointSeedDst` and
    //    `copy_tile_into_seed_dst` on a compact 128x96 (four 64x48 tiles) image
    //    so Miri Stacked Borrows + Tree Borrows verify raw-pointer provenance fast.
    let (mw, mh) = (128usize, 96usize);
    let mini_px = make_synthetic_text_frame(mw, mh, bg, fg, 7, false, false);
    let mp = mini_px.as_ptr().cast::<Vec4u8>();
    // SAFETY: `mini_px` has exact length `mw * mh * 4`.
    let maos = unsafe { BufferPointer::new(&mp, mw * mh) };
    let mimg = ImagePointer::new(maos, mw, mh, mw);
    let rects = [
        TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 48,
        },
        TileRect {
            x: 64,
            y: 0,
            w: 64,
            h: 48,
        },
        TileRect {
            x: 0,
            y: 48,
            w: 64,
            h: 48,
        },
        TileRect {
            x: 64,
            y: 48,
            w: 64,
            h: 48,
        },
    ];
    let mut offs = [0usize; 4];
    let mut total_px = 0usize;
    for (i, r) in rects.iter().enumerate() {
        offs[i] = total_px;
        total_px += (r.w as usize) * (r.h as usize);
    }
    let mut par_px = Vec::with_capacity(total_px);
    let dst = DisjointSeedDst {
        base: par_px.as_mut_ptr(),
        cap_px: total_px,
    };
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                loop {
                    let ti = next.fetch_add(1, Ordering::Relaxed);
                    if ti >= rects.len() {
                        break;
                    }
                    // SAFETY: Each `ti` owns a strictly disjoint `[offs[ti]..offs[ti]+w*h)` slice.
                    unsafe { copy_tile_into_seed_dst(mimg, rects[ti], dst, offs[ti]) };
                }
            });
        }
    });
    // SAFETY: All 4 tiles were copied across `0..total_px` before `scope` joined.
    unsafe { par_px.set_len(total_px) };
    for (i, r) in rects.iter().enumerate() {
        let w = r.w as usize;
        let h = r.h as usize;
        for row in 0..h {
            let dst_off = offs[i] + row * w;
            let src_off = ((r.y as usize + row) * mw + r.x as usize) * 4;
            for x in 0..w {
                let p = par_px[dst_off + x];
                assert_eq!(
                    [p.0, p.1, p.2, p.3],
                    mini_px[src_off + x * 4..src_off + x * 4 + 4]
                );
            }
        }
    }

    // 2. Cross-row reuse gate: 2 tile rows where row 0 repeats the same glyphs
    //    horizontally across 2 tiles (>= 5% cross-tile reuse) while row 1 uses
    //    a disjoint ink color (0% cross-row reuse) must be rejected.
    let tile_r0 = make_synthetic_text_frame(64, 48, bg, fg, 7, false, false);
    let tile_r1 = make_synthetic_text_frame(64, 48, bg, [40, 210, 120], 7, false, false);
    let p0 = tile_r0.as_ptr().cast::<Vec4u8>();
    let p1 = tile_r1.as_ptr().cast::<Vec4u8>();
    // SAFETY: `tile_r0` and `tile_r1` each have `64 * 48` pixels and outlive `views`.
    let img0 = ImagePointer::new(unsafe { BufferPointer::new(&p0, 64 * 48) }, 64, 48, 64);
    // SAFETY: `tile_r1` has `64 * 48` pixels and outlives `views`.
    let img1 = ImagePointer::new(unsafe { BufferPointer::new(&p1, 64 * 48) }, 64, 48, 64);
    let tile_rect = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 48,
    };
    let views = [
        (img0, tile_rect, 0u16),
        (img0, tile_rect, 0u16),
        (img1, tile_rect, 1u16),
        (img1, tile_rect, 1u16),
    ];
    assert!(
        build_raw_band_dict_from_views_with(arch::ScalarKernel, &views, 32 * 1024, None).is_none(),
        "0% cross-row column reuse across >= 2 tile rows must be rejected"
    );

    // 3. Full sequential vs parallel `OwnedSeedTiles::snapshot_from_image` parity
    //    and `grid_row` preservation on a 2x2 grid (`320x320`).
    #[cfg(not(miri))]
    {
        let (w, h) = (320usize, 320usize);
        let frame_px = make_synthetic_text_frame(w, h, bg, fg, 19, false, false);
        let p = frame_px.as_ptr().cast::<Vec4u8>();
        // SAFETY: `frame_px` has exact length `w * h * 4`.
        let aos = unsafe { BufferPointer::new(&p, w * h) };
        let img = ImagePointer::new(aos, w, h, w);
        let seq = OwnedSeedTiles::snapshot_from_image(img, arch::Tier::detect(), None)
            .expect("synthetic text frame must yield seed tiles");
        let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
        let par = OwnedSeedTiles::snapshot_from_image(img, arch::Tier::detect(), Some(&mut comp))
            .expect("parallel snapshot must yield seed tiles");
        assert_eq!(seq.tiles, par.tiles);
        assert_eq!(seq.pixels, par.pixels);
        assert!(
            seq.tiles.iter().any(|&(_, _, _, r)| r == 0)
                && seq.tiles.iter().any(|&(_, _, _, r)| r == 1),
            "320x320 seed tiles must preserve distinct grid_row values"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_cross_surface_pool_reuse_tab_switch_and_dual_pane_end_to_end() {
    let w = 1024usize;
    let h = 1024usize;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };

    let dark_bg = [28, 30, 34];
    let light_bg = [248, 248, 250];
    let dark_tab_a1 = make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 1, false, false);
    let dark_tab_a2 = make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 17, false, false);
    let dark_tab_a2_def =
        make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 23, false, false);
    let dark_sibling = make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 33, false, false);
    let light_tab_b1 = make_synthetic_text_frame(w, h, light_bg, [24, 24, 30], 5, false, false);
    let light_tab_b2 = make_synthetic_text_frame(w, h, light_bg, [24, 24, 30], 21, false, false);
    let light_tab_b2_def =
        make_synthetic_text_frame(w, h, light_bg, [24, 24, 30], 27, false, false);
    let dark_alt_font = make_synthetic_font_frame(w, h, dark_bg, [180, 235, 195], 51, 24, 16, 11);
    let dark_alt_font2 = make_synthetic_font_frame(w, h, dark_bg, [180, 235, 195], 67, 24, 16, 11);
    let dark_alt_font3 = make_synthetic_font_frame(w, h, dark_bg, [180, 235, 195], 71, 24, 16, 11);

    // Dual-pane frames built from fresh uncached seeds so tiles actually encode
    // through `filter_band_reprow_leaf_dict` instead of hitting L2 cache.
    let dark_dual_src = make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 71, false, false);
    let dark_dual_src2 =
        make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 83, false, false);
    let light_dual_src = make_synthetic_text_frame(w, h, light_bg, [24, 24, 30], 73, false, false);
    let dark_alt_dual_src =
        make_synthetic_font_frame(w, h, dark_bg, [180, 235, 195], 79, 24, 16, 11);
    let mut dual_bg_pane = vec![0u8; w * h * 4];
    let mut dual_font_pane = vec![0u8; w * h * 4];
    for y in 0..h {
        let row_off = y * w * 4;
        let half_b = (w / 2) * 4;
        dual_bg_pane[row_off..row_off + half_b]
            .copy_from_slice(&dark_dual_src[row_off..row_off + half_b]);
        dual_bg_pane[row_off + half_b..row_off + w * 4]
            .copy_from_slice(&light_dual_src[row_off + half_b..row_off + w * 4]);
        dual_font_pane[row_off..row_off + half_b]
            .copy_from_slice(&dark_dual_src2[row_off..row_off + half_b]);
        dual_font_pane[row_off + half_b..row_off + w * 4]
            .copy_from_slice(&dark_alt_dual_src[row_off + half_b..row_off + w * 4]);
    }

    let cfg = TileCacheConfig::new(8 * 1024 * 1024, 1024).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut canvas = vec![0u8; w * h * 4];
    let client = ClientId(1);

    let send_full = |px: &[u8],
                     surf: WlSurfaceId,
                     shadow: &mut ShadowBuffer,
                     srv: &mut ServerTileCache,
                     cli: &mut ClientTileCache,
                     comp: &mut ShardingCompressor,
                     decomp: &mut ShardingDecompressor,
                     dst: &mut [u8]|
     -> (Vec<BandDictOp>, Vec<u32>) {
        let mut out_stream = None;
        let p = px.as_ptr();
        // SAFETY: `px` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, px.len()) };
        filter_and_compress_full_streaming(
            bp,
            client,
            surf,
            meta,
            CompressionMode::Lossless,
            Some(shadow),
            Some(srv),
            comp,
            |st| out_stream = Some(st),
        );
        let st = out_stream.unwrap();
        let ops = st.header.dict_ops.clone();
        let mut tile_dict_ids = Vec::new();
        let (tx, rx) = crossbeam_channel::unbounded();
        for t in st.tiles.iter() {
            if let TilePayload::Leaf(LeafPayload::BandRepRow { dict_id, .. }) = &t.payload
                && *dict_id != 0
            {
                tile_dict_ids.push(*dict_id);
            }
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let validated = ValidatedTileStream::new(CompressedTileStream {
            header: st.header,
            tiles: rx,
        })
        .unwrap();
        decompress_and_unfilter_streaming(validated, decomp, dst, Some(cli)).unwrap();
        assert_eq!(dst, px);
        (ops, tile_dict_ids)
    };

    // 1. Window 1 builds `dict_dark` via 2-stage Ski-Rental + async builder.
    let mut sh1 = ShadowBuffer::new();
    let (ops, _) = send_full(
        &dark_tab_a1,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops.is_empty());
    let (ops, _) = send_full(
        &dark_tab_a2,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops.is_empty());
    srv.wait_for_pending_dict_build();
    let (ops, _) = send_full(
        &dark_tab_a2_def,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops.iter().any(|op| matches!(op, BandDictOp::Define { .. })));
    let dict_dark = srv
        .band_dicts()
        .surface_dict_id(client, WlSurfaceId(1))
        .unwrap();

    // 2. Sibling Window 2 (`22.4`) reuses `dict_dark` immediately on Frame 1 with ZERO Define!
    let mut sh2 = ShadowBuffer::new();
    let (ops_sib, sib_ids) = send_full(
        &dark_sibling,
        WlSurfaceId(2),
        &mut sh2,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(
        ops_sib.is_empty(),
        "sibling window must reuse pooled dict without Define, got {ops_sib:?}"
    );
    assert_eq!(
        srv.band_dicts().surface_dict_id(client, WlSurfaceId(2)),
        Some(dict_dark)
    );
    assert!(sib_ids.iter().all(|&id| id == dict_dark) && !sib_ids.is_empty());

    // Closing Window 2 must NOT retire `dict_dark` while Window 1 still owns it.
    srv.retire_surface_band_dict(client, WlSurfaceId(2));

    // 3. Single-surface Tab A -> Tab B -> Tab A (`22.4`) on Window 1.
    let (ops_b1, _) = send_full(
        &light_tab_b1,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    // `dict_dark` stays active in pool (not retired!), Window 1 detached onto Ski-Rental Frame 1.
    assert!(ops_b1.is_empty());
    assert_eq!(srv.band_dicts().active_count(), 1);
    assert_eq!(
        srv.band_dicts().surface_dict_id(client, WlSurfaceId(1)),
        None
    );

    let (ops_b2, _) = send_full(
        &light_tab_b2,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops_b2.is_empty());
    srv.wait_for_pending_dict_build();
    let (ops_b3, _) = send_full(
        &light_tab_b2_def,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(
        ops_b3
            .iter()
            .any(|op| matches!(op, BandDictOp::Define { .. }))
    );
    let dict_light = srv
        .band_dicts()
        .surface_dict_id(client, WlSurfaceId(1))
        .unwrap();
    assert_ne!(dict_light, dict_dark);
    assert_eq!(srv.band_dicts().active_count(), 2);

    // Switch Window 1 back to an uncached Tab A frame: instant zero-Define reattach to `dict_dark`!
    let dark_tab_a3 = make_synthetic_text_frame(w, h, dark_bg, [224, 224, 218], 49, false, false);
    let (ops_back_a, back_a_ids) = send_full(
        &dark_tab_a3,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(
        ops_back_a.is_empty(),
        "Tab A return must not rebuild dict: {ops_back_a:?}"
    );
    assert_eq!(
        srv.band_dicts().surface_dict_id(client, WlSurfaceId(1)),
        Some(dict_dark)
    );
    assert!(!back_a_ids.is_empty() && back_a_ids.iter().all(|&id| id == dict_dark));

    // Switch Window 1 back to an uncached Tab B frame: instant zero-Define reattach to `dict_light`!
    let light_tab_b3 = make_synthetic_text_frame(w, h, light_bg, [24, 24, 30], 53, false, false);
    let (ops_back_b, back_b_ids) = send_full(
        &light_tab_b3,
        WlSurfaceId(1),
        &mut sh1,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(
        ops_back_b.is_empty(),
        "Tab B return must not rebuild dict: {ops_back_b:?}"
    );
    assert_eq!(
        srv.band_dicts().surface_dict_id(client, WlSurfaceId(1)),
        Some(dict_light)
    );
    assert!(!back_b_ids.is_empty() && back_b_ids.iter().all(|&id| id == dict_light));

    // 4. Build a third dict (`dark_alt_font`, same dark bg, different font) on Window 3.
    let mut sh3 = ShadowBuffer::new();
    let _ = send_full(
        &dark_alt_font,
        WlSurfaceId(3),
        &mut sh3,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    let (ops_alt_trigger, _) = send_full(
        &dark_alt_font2,
        WlSurfaceId(3),
        &mut sh3,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops_alt_trigger.is_empty());
    srv.wait_for_pending_dict_build();
    let (ops_alt, _) = send_full(
        &dark_alt_font3,
        WlSurfaceId(3),
        &mut sh3,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(
        ops_alt
            .iter()
            .any(|op| matches!(op, BandDictOp::Define { .. }))
    );
    let dict_dark_alt = srv
        .band_dicts()
        .surface_dict_id(client, WlSurfaceId(3))
        .unwrap();
    assert_eq!(srv.band_dicts().active_count(), 3);

    // 5. Dual-bg pane (`25.4`): tiles on left use `dict_dark`, tiles on right use `dict_light`!
    let mut sh4 = ShadowBuffer::new();
    let (ops_dual_bg, dual_bg_ids) = send_full(
        &dual_bg_pane,
        WlSurfaceId(4),
        &mut sh4,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops_dual_bg.is_empty());
    assert!(
        dual_bg_ids.contains(&dict_dark) && dual_bg_ids.contains(&dict_light),
        "expected both dict_dark ({dict_dark}) and dict_light ({dict_light}) in dual-bg frame, got {dual_bg_ids:?}"
    );

    // 6. Same-bg dual-font pane (`25.4`): tiles on left use `dict_dark`, tiles on right use `dict_dark_alt`!
    let mut sh5 = ShadowBuffer::new();
    let (ops_dual_font, dual_font_ids) = send_full(
        &dual_font_pane,
        WlSurfaceId(5),
        &mut sh5,
        &mut srv,
        &mut cli,
        &mut comp,
        &mut decomp,
        &mut canvas,
    );
    assert!(ops_dual_font.is_empty());
    assert!(
        dual_font_ids.contains(&dict_dark) && dual_font_ids.contains(&dict_dark_alt),
        "expected both dict_dark ({dict_dark}) and dict_dark_alt ({dict_dark_alt}) in same-bg dual-font frame, got {dual_font_ids:?}"
    );

    // Verify exact server/client L2 refcount lockstep across all 3 active dicts!
    assert_eq!(
        srv.band_dicts().active_count(),
        cli.band_dicts().active_count()
    );
    assert_eq!(srv.band_dicts().live_count(), cli.band_dicts().live_count());
    for id in [dict_dark, dict_light, dict_dark_alt] {
        assert_eq!(
            srv.band_dicts().l2_refcount(id),
            cli.band_dicts().l2_refcount(id),
            "L2 refcount mismatch for dict_id={id}"
        );
    }
}

#[test]
fn test_fast_pool_stratification_and_pending_build_probe_skip_miri_safe() {
    // Native runs 1024x512 (4x2 grid of 256x256 tiles). Under Miri, use 325x64
    // (256x64 full tile 0 + 69x64 odd-tail tile 1, `69 = 4*16 + 5` AVX-512 tail,
    // `stride = 325 > 256`), synthesizing tile 0 directly as light and tile 1 as
    // dark in a single buffer to avoid allocating two full frames and 256
    // per-row slice copies under Tree Borrows.
    let (w, h) = if cfg!(miri) {
        (325usize, 64usize)
    } else {
        (1024usize, 512usize)
    };
    let mixed_px = if cfg!(miri) {
        let mut buf =
            make_synthetic_text_frame(w, h, [28, 30, 34], [224, 224, 218], 13, false, false);
        let tile0_w = TILE_W.min(w);
        let light_tile =
            make_synthetic_text_frame(tile0_w, h, [246, 246, 244], [22, 24, 28], 17, false, false);
        for (dst_row, src_row) in buf
            .chunks_exact_mut(w * 4)
            .zip(light_tile.chunks_exact(tile0_w * 4))
        {
            dst_row[..tile0_w * 4].copy_from_slice(src_row);
        }
        buf
    } else {
        let mut buf =
            make_synthetic_text_frame(w, h, [28, 30, 34], [224, 224, 218], 13, false, false);
        let light_px =
            make_synthetic_text_frame(w, h, [246, 246, 244], [22, 24, 28], 17, false, false);
        for (dst_row, src_row) in buf
            .chunks_exact_mut(w * 4)
            .take(256.min(h))
            .zip(light_px.chunks_exact(w * 4))
        {
            dst_row[..256 * 4].copy_from_slice(&src_row[..256 * 4]);
        }
        buf
    };
    let mp = mixed_px.as_ptr().cast::<Vec4u8>();
    // SAFETY: `mixed_px` has exact length `w * h * 4`.
    let maos = unsafe { BufferPointer::new(&mp, w * h) };
    let mimg = ImagePointer::new(maos, w, h, w);

    let (cols, first_hit) =
        sample_surface_ink_cols_with_mode(mimg, arch::Tier::detect(), SurfaceSampleMode::FastPool);
    assert!(first_hit.is_some());
    assert!(cols.len() >= 6);
    // Verify per-tile stratification: no single 256x256 tile contributes > 4 columns.
    let mut per_tile_counts = std::collections::HashMap::<(u32, u32), usize>::new();
    for c in &cols {
        *per_tile_counts
            .entry((c.abs_x / TILE_W as u32, c.abs_y0 / TILE_H as u32))
            .or_insert(0) += 1;
    }
    assert!(
        per_tile_counts.values().all(|&cnt| cnt <= 4),
        "FastPool must cap sampled columns at 4 per tile, got {per_tile_counts:?}"
    );
    assert!(
        per_tile_counts.len() >= 2,
        "FastPool must stratify across multiple tiles, got {per_tile_counts:?}"
    );
}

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
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use rkyv::util::AlignedVec;

use super::assert_canvas_matches_frame;
use super::fill_smooth_photo;
use super::fill_ui_text;
use super::rect_psnr_rgb;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ClientTileCache;
use crate::filtering::FrameHints;
use crate::filtering::RowDiffKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rects_in_place_parallel;
use crate::filtering::arch;
use crate::filtering::compute_partial_row_bands;
use crate::filtering::decode::validate_tile_rects;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::encode::STACK_HOME_TILES_CAP;
use crate::filtering::encode::filter_and_compress_full_streaming_with_tier;
use crate::filtering::encode::filter_and_compress_incremental_streaming_with_tier;
use crate::filtering::encode::tile_quadrants;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::CROP_CACHE_LOOKUP_MIN_PIXELS;
use crate::filtering::phase_a::CROP_MAX_AREA_PCT;
use crate::filtering::phase_a::MAX_STACK_OWNERS;
use crate::filtering::phase_a::PhaseASchedule;
use crate::filtering::phase_a::QuadBbox;
#[cfg(not(miri))]
use crate::filtering::phase_a::STACK_HASH_CAP;
use crate::filtering::phase_a::ScanSubBand;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::phase_a::WorkBucket;
use crate::filtering::phase_a::WorkStealIter;
use crate::filtering::phase_a::contiguous_slice;
use crate::filtering::phase_a::merge_cropped_quad_slots;
use crate::filtering::phase_a::phase_b_owner_full_entry;
use crate::filtering::phase_a::phase_b_owner_non_scroll;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::sub_band_idx_for_rect;
use crate::filtering::tile_cache;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

/// Verifies exact `SlotDirty`, 128-bit keyed hash, [`RectScanMeta`], and
/// `shadow` byte parity across every supported tier for quadrants
/// transitioning from clean -> small crop -> large crop (`>= 1024 px`) ->
/// `bbox.full` at row 0, mid-quadrant, and last row (under both
/// `cache_non_empty = false` and `true`, `HAS_ALPHA = false` and `true`,
/// clipped edge quadrants, `n_qx > STACK_HASH_CAP`, and scroll columns).
#[test]
fn test_quadrant_bbox_transitions_hash_meta_and_shadow_parity() {
    let key = tile_hash::TileHashKey::from_seed(0xC0DE_5168_CAFE_BEEF);
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    let fill_frame = |w: usize, h: usize, stride: usize, seed: u32, garbage_x: bool| -> Vec<u8> {
        let mut base_row = vec![0u8; w * 4];
        for x in 0..w {
            let off = x * 4;
            let v = (x as u32).wrapping_mul(31).wrapping_add(seed);
            base_row[off] = (v & 0xFF) as u8;
            base_row[off + 1] = ((v >> 3) & 0xFF) as u8;
            base_row[off + 2] = ((v >> 7) & 0xFF) as u8;
            base_row[off + 3] = if garbage_x {
                ((v >> 11) ^ 0xA5) as u8
            } else {
                0xFF
            };
        }
        let mut buf = vec![0u8; h * stride];
        for y in 0..h {
            let row = &mut buf[y * stride..y * stride + w * 4];
            row.copy_from_slice(&base_row);
            let ym = (y as u32).wrapping_mul(17);
            let stamp = [
                (ym & 0xFF) as u8,
                ((ym >> 3) & 0xFF) as u8,
                ((ym >> 7) & 0xFF) as u8,
            ];
            for px in (0..w).step_by(8) {
                let off = px * 4;
                row[off] ^= stamp[0];
                row[off + 1] ^= stamp[1];
                row[off + 2] ^= stamp[2];
                if garbage_x {
                    row[off + 3] ^= (y as u8).wrapping_mul(13);
                }
            }
        }
        buf
    };

    let verify_band = |width: usize,
                       height: usize,
                       stride: usize,
                       base_shadow: &[u8],
                       src: &[u8],
                       has_alpha: bool,
                       cache_non_empty: bool,
                       with_scans: bool,
                       label: &str| {
        let n_qx = width.div_ceil(SUBTILE_W);
        let sub_bands = [ScanSubBand::RowBand2D {
            y0: 0,
            y1: height as u32,
            slot_base: 0,
        }];

        // Scalar reference via `ScalarKernel` + `hash_rect_from_shadow`.
        let mut ref_shadow = base_shadow.to_vec();
        let mut ref_slots = vec![SlotDirty::Clean; n_qx];
        let mut ref_hashes = vec![tile_hash::TileHashResult::EMPTY; n_qx];
        let max_crop_for = |cw: usize, ch: usize| (cw * ch * CROP_MAX_AREA_PCT) / 100;
        for qx in 0..n_qx {
            let x0 = qx * SUBTILE_W;
            let cw = (width - x0).min(SUBTILE_W);
            let mut bbox = QuadBbox::CLEAN;
            for y in 0..height {
                let row_off = y * stride + x0 * 4;
                let src_px: &[Vec4u8] = bytemuck::cast_slice(&src[row_off..row_off + cw * 4]);
                let sp = src_px.as_ptr();
                let bp = unsafe { BufferPointer::new(&sp, cw) };
                let dst_px: &mut [Vec4u8] =
                    bytemuck::cast_slice_mut(&mut ref_shadow[row_off..row_off + cw * 4]);
                if bbox.full {
                    dst_px.copy_from_slice(src_px);
                } else {
                    let span = if has_alpha {
                        ScalarKernel.diff_and_update_row::<true>(bp, dst_px)
                    } else {
                        ScalarKernel.diff_and_update_row::<false>(bp, dst_px)
                    };
                    if let Some((fx, lx)) = span {
                        bbox.record_row(y, fx, lx, max_crop_for(cw, height));
                    }
                }
            }
            let qrect = TileRect {
                x: x0 as u32,
                y: 0,
                w: cw as u32,
                h: height as u32,
            };
            if bbox.full {
                ref_slots[qx] = SlotDirty::Full;
                if with_scans {
                    ref_hashes[qx] = if has_alpha {
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<true>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    } else {
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<false>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    };
                }
            } else if bbox.is_dirty() {
                let area =
                    usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                let has_quad_hash =
                    with_scans && cache_non_empty && area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
                ref_slots[qx] = SlotDirty::Cropped {
                    min_x: bbox.min_x,
                    max_x: bbox.max_x,
                    min_y: bbox.min_y,
                    max_y: bbox.max_y,
                    has_quad_hash,
                };
                if has_quad_hash {
                    ref_hashes[qx] = if has_alpha {
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<true>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    } else {
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<false>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    };
                }
            }
        }

        let src_ptr = src.as_ptr();
        // SAFETY: `src` stays live for the duration of the test loop.
        let bp = unsafe { BufferPointer::new(&src_ptr, src.len()) };
        // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
        let aos = unsafe { bp.cast::<Vec4u8>() };
        let stride_px = stride / 4;
        let src_img = ImagePointer::new(aos, width, height, stride_px);

        for &tier in &tiers {
            let mut shadow_buf = base_shadow.to_vec();
            let shadow = DisjointImageMut::from_slice(&mut shadow_buf, stride);
            let dirty_slots: Vec<AtomicU32> = (0..n_qx)
                .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                .collect();
            let mut scans = tile_cache::SlotScans::new(n_qx, key);
            let bucket = WorkBucket::new(0, sub_bands.len());
            let schedule = PhaseASchedule::single(&bucket, None);
            // SAFETY: Single-threaded test owns all `sub_bands` in `shadow_buf`.
            unsafe {
                crate::filtering::phase_a::diff_and_update_worker(
                    tier,
                    has_alpha,
                    bp,
                    src_img,
                    shadow,
                    stride,
                    n_qx,
                    &sub_bands,
                    &dirty_slots,
                    with_scans.then_some(&scans),
                    cache_non_empty,
                    None,
                    &schedule,
                    0,
                );
            }

            let scans_slice = scans.as_slice();
            for qx in 0..n_qx {
                let got_slot = SlotDirty::decode(dirty_slots[qx].load(Ordering::Relaxed));
                assert_eq!(
                    got_slot, ref_slots[qx],
                    "{label}: tier={tier:?} qx={qx} has_alpha={has_alpha} cache={cache_non_empty} scans={with_scans}"
                );
                let needs_hash = matches!(
                    got_slot,
                    SlotDirty::Full
                        | SlotDirty::Cropped {
                            has_quad_hash: true,
                            ..
                        }
                ) && with_scans;
                if needs_hash {
                    let got_scan = scans_slice[qx];
                    assert_eq!(
                        got_scan, ref_hashes[qx],
                        "{label}: hash/meta mismatch tier={tier:?} qx={qx} has_alpha={has_alpha} cache={cache_non_empty}"
                    );
                }
                // Verify canonical shadow bytes match `ref_shadow` on every pixel.
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                for y in 0..height {
                    let off = y * stride + x0 * 4;
                    let g = &shadow_buf[off..off + cw * 4];
                    let e = &ref_shadow[off..off + cw * 4];
                    if has_alpha {
                        assert_eq!(
                            g, e,
                            "{label}: argb shadow mismatch tier={tier:?} qx={qx} y={y}"
                        );
                    } else {
                        for (px, (gp, ep)) in g
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(e.as_chunks::<4>().0.iter())
                            .enumerate()
                        {
                            assert_eq!(
                                &gp[..3],
                                &ep[..3],
                                "{label}: xrgb shadow mismatch tier={tier:?} qx={qx} y={y} px={px}"
                            );
                        }
                    }
                }
            }
        }
    };

    // Case 1: Mixed transitions in one 7-quadrant band (clipped right edge
    // `width = 6 * 128 + 37 = 805`, `height = 128` or `32` under Miri):
    // - Q0: 100% clean (plus alpha-only noise under Xrgb)
    // - Q1: small crop `< 1024 px` (stays `Cropped { has_quad_hash: false }`)
    // - Q2: large crop `>= 1024 px`, never `bbox.full` (`Cropped { has_quad_hash }`)
    // - Q3: clean prefix -> crosses `>= 1024 px` at `ry = 12` -> `bbox.full` mid-band
    // - Q4: solid opaque tile transitioning to `bbox.full` mid-band
    // - Q5: escalates to `bbox.full` on the VERY LAST row (`ry = height - 1`)
    // - Q6: clipped right edge (`cw = 37`) solid translucent transitioning mid-band
    #[cfg(not(miri))]
    let band_h = 128usize;
    #[cfg(miri)]
    let band_h = 20usize;
    let width = 6 * SUBTILE_W + 37;
    let stride = (width + 5) * 4;
    for has_alpha in [false, true] {
        let base = fill_frame(width, band_h, stride, 11, !has_alpha);
        let mut src = base.clone();

        // Q0: alpha-only perturbation when `!has_alpha` (must remain Clean).
        if !has_alpha {
            for y in 0..band_h {
                src[y * stride + 7 * 4 + 3] ^= 0x55;
            }
        }

        // Q1: small crop (`20 x 10 = 200 px < 1024 px`).
        for y in 3..13 {
            for x in 10..30 {
                src[y * stride + (SUBTILE_W + x) * 4] ^= 0x33;
            }
        }

        // Q2: large crop (`64 x 17 = 1088 px >= 1024 px`, `< 45%` of quadrant).
        let q2_h = if cfg!(miri) {
            17
        } else {
            (band_h / 4).max(20).min(band_h)
        };
        for y in 2..(2 + q2_h).min(band_h) {
            for x in 4..68 {
                src[y * stride + (2 * SUBTILE_W + x) * 4 + 1] ^= 0x44;
            }
        }

        // Q3: clean prefix (`0..4`), then `128`-px wide strip causing
        // `>= 1024 px` at `ry = 11` and `bbox.full` mid-band.
        for y in 4..band_h {
            for x in 0..SUBTILE_W {
                src[y * stride + (3 * SUBTILE_W + x) * 4 + 2] ^= 0x77;
            }
        }

        // Q4: solid opaque target color across entire quadrant (tests
        // `still_solid == true` through `StartAbsorb -> AbsorbShadow -> CopyAndAbsorb`).
        let solid_opq_row = [0x22u8, 0x44, 0x66, 0xFF].repeat(SUBTILE_W);
        for y in 0..band_h {
            let off = y * stride + 4 * SUBTILE_W * 4;
            src[off..off + SUBTILE_W * 4].copy_from_slice(&solid_opq_row);
        }

        // Q5: one dirty pixel on row 0 (`x = 0`) and one dirty pixel on the
        // very last row (`y = band_h - 1, x = 127`) -> bbox jumps from
        // `1x1 = 1 px` directly to `128 x band_h` (`bbox.full`) on the LAST row!
        src[5 * SUBTILE_W * 4] ^= 0x19;
        src[(band_h - 1) * stride + (5 * SUBTILE_W + SUBTILE_W - 1) * 4 + 1] ^= 0x2A;

        // Q6: clipped right edge (`cw = 37`), solid translucent target color.
        let solid_tr_row = [0x10u8, 0x80, 0xC0, if has_alpha { 0x7F } else { 0x33 }].repeat(37);
        for y in 0..band_h {
            let off = y * stride + 6 * SUBTILE_W * 4;
            src[off..off + 37 * 4].copy_from_slice(&solid_tr_row);
        }

        let combos: &[(bool, bool)] = if cfg!(miri) {
            &[(true, true)]
        } else {
            &[(false, false), (false, true), (true, false), (true, true)]
        };
        for &(cache_non_empty, with_scans) in combos {
            verify_band(
                width,
                band_h,
                stride,
                &base,
                &src,
                has_alpha,
                cache_non_empty,
                with_scans,
                "mixed_transitions",
            );
        }
    }

    // Case 2: Row-0 immediate `bbox.full` escalation (`height = 1` band) +
    // all-quadrants-full early exit (`copy_and_absorb_band_rows` on `height = 16`).
    let case2_h = if cfg!(miri) { 4usize } else { 16usize };
    let w_case = if cfg!(miri) {
        2 * SUBTILE_W + 19
    } else {
        3 * SUBTILE_W + 19
    };
    let solid_q1_row = [0xABu8, 0xCD, 0xEF, 0xFF].repeat(SUBTILE_W);
    for (h_case, label) in [(1usize, "row0_full"), (case2_h, "all_full_copy_absorb")] {
        let st_case = w_case * 4;
        for has_alpha in [false, true] {
            let base = fill_frame(w_case, h_case, st_case, 5, !has_alpha);
            let mut src = fill_frame(w_case, h_case, st_case, 99, !has_alpha);
            // Make Q1 solid opaque to exercise mixed solid + non-solid in
            // `copy_and_absorb_band_rows`.
            for y in 0..h_case {
                let off = y * st_case + SUBTILE_W * 4;
                src[off..off + SUBTILE_W * 4].copy_from_slice(&solid_q1_row);
            }
            verify_band(
                w_case, h_case, st_case, &base, &src, has_alpha, true, true, label,
            );
            if !cfg!(miri) {
                verify_band(
                    w_case, h_case, st_case, &base, &src, has_alpha, false, true, label,
                );
            }
        }
    }

    // Case 3: Wide frame exceeding `STACK_HASH_CAP` (`35` quadrants = 4463 px)
    // to exercise heap fallback in both active-band paths.
    #[cfg(not(miri))]
    {
        let wide_w = (STACK_HASH_CAP + 3) * SUBTILE_W - 17;
        let wide_h = 20usize;
        let wide_stride = wide_w * 4;
        let base = fill_frame(wide_w, wide_h, wide_stride, 7, true);
        let mut src = base.clone();
        // Trigger `bbox.full` on first, middle, and clipped last quadrant.
        for qx in [0, STACK_HASH_CAP, STACK_HASH_CAP + 2] {
            let x0 = qx * SUBTILE_W;
            let cw = (wide_w - x0).min(SUBTILE_W);
            for y in 0..wide_h {
                for x in 0..cw {
                    src[y * wide_stride + (x0 + x) * 4] ^= 0x55;
                }
            }
        }
        verify_band(
            wide_w,
            wide_h,
            wide_stride,
            &base,
            &src,
            false,
            true,
            true,
            "wide_heap_hashers",
        );
    }

    // Case 4: Scroll column (`move_up = true` and `false`) where quadrants
    // transition clean -> cropped -> `bbox.full` at row 0, mid-quadrant, and
    // last row across all supported tiers.
    let s_band_h = if cfg!(miri) { 16usize } else { SUBTILE_H };
    let sw = if cfg!(miri) {
        SUBTILE_W + 19
    } else {
        2 * SUBTILE_W + 31
    };
    let sh = 2 * s_band_h;
    let s_stride = (sw + 3) * 4;
    let s_n_qx = sw.div_ceil(SUBTILE_W);
    let s_bands = [
        ScanSubBand::RowBand2D {
            y0: 0,
            y1: s_band_h as u32,
            slot_base: 0,
        },
        ScanSubBand::RowBand2D {
            y0: s_band_h as u32,
            y1: sh as u32,
            slot_base: s_n_qx,
        },
    ];
    let total_s_slots = 2 * s_n_qx;
    let s_shift = if cfg!(miri) { 4i32 } else { 16i32 };
    let scroll_cases: Vec<(i32, bool)> = if cfg!(miri) {
        vec![(-s_shift, false), (s_shift, true)]
    } else {
        vec![
            (-s_shift, false),
            (-s_shift, true),
            (s_shift, false),
            (s_shift, true),
        ]
    };
    for (dy, has_alpha) in scroll_cases {
        let shift = dy.unsigned_abs();
        let (src_y, dst_y) = if dy < 0 { (shift, 0) } else { (0, shift) };
        let sr = CopyRect {
            src_x: 0,
            src_y,
            dst_x: 0,
            dst_y,
            w: sw as u32,
            h: sh as u32 - shift,
        };
        let base = fill_frame(sw, sh, s_stride, 21, !has_alpha);
        let mut expected_shadow = base.clone();
        // Apply reference scroll blit to `expected_shadow` first.
        let shift = dy.unsigned_abs() as usize;
        let copy_h = sh - shift;
        if dy < 0 {
            for y in 0..copy_h {
                let dst_off = y * s_stride;
                let src_off = (y + shift) * s_stride;
                expected_shadow.copy_within(src_off..src_off + sw * 4, dst_off);
            }
        } else {
            for y in (shift..sh).rev() {
                let dst_off = y * s_stride;
                let src_off = (y - shift) * s_stride;
                expected_shadow.copy_within(src_off..src_off + sw * 4, dst_off);
            }
        }
        // Build `src` as exact scrolled image + mid-quadrant full diff
        // in Q0 (top band) + last-row full diff in Q1 (bottom band).
        let mut src = expected_shadow.clone();
        for y in 0..s_band_h {
            for x in 0..SUBTILE_W {
                src[y * s_stride + x * 4] ^= 0x41;
            }
        }
        src[s_band_h * s_stride + SUBTILE_W * 4] ^= 0x22;
        src[(sh - 1) * s_stride + (sw - 1) * 4 + 2] ^= 0x33;

        let sp = src.as_ptr();
        // SAFETY: `src` stays live for the duration of the test loop.
        let bp = unsafe { BufferPointer::new(&sp, src.len()) };
        // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
        let aos = unsafe { bp.cast::<Vec4u8>() };
        let s_stride_px = s_stride / 4;
        let src_img = ImagePointer::new(aos, sw, sh, s_stride_px);

        let cache_modes: &[bool] = if cfg!(miri) { &[true] } else { &[false, true] };
        for &cache_non_empty in cache_modes {
            // Run scalar tier as reference, compare every tier against it.
            let mut ref_slots_raw = Vec::new();
            let mut ref_scans_vec = Vec::new();
            let mut ref_shadow_final = Vec::new();
            for (t_idx, &tier) in tiers.iter().enumerate() {
                let mut sh_buf = base.clone();
                let shadow = DisjointImageMut::from_slice(&mut sh_buf, s_stride);
                let dirty_slots: Vec<AtomicU32> = (0..total_s_slots)
                    .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                    .collect();
                let mut scans = tile_cache::SlotScans::new(total_s_slots, key);
                let next_sub = AtomicUsize::new(0);
                // SAFETY: Single-threaded test owns all `s_bands` in `sh_buf`.
                unsafe {
                    crate::filtering::phase_a::diff_and_update_scroll_worker(
                        tier,
                        has_alpha,
                        bp,
                        src_img,
                        shadow,
                        s_stride,
                        s_n_qx,
                        &s_bands,
                        sr,
                        &dirty_slots,
                        Some(&scans),
                        cache_non_empty,
                        &next_sub,
                    );
                }
                let raw_slots: Vec<u32> = dirty_slots
                    .iter()
                    .map(|s| s.load(Ordering::Relaxed))
                    .collect();
                let scans_slice = scans.as_slice();
                let mut got_scans = Vec::with_capacity(total_s_slots);
                for (slot_idx, &raw) in raw_slots.iter().enumerate() {
                    let decoded = SlotDirty::decode(raw);
                    let needs_hash = matches!(
                        decoded,
                        SlotDirty::Full
                            | SlotDirty::Cropped {
                                has_quad_hash: true,
                                ..
                            }
                    );
                    if needs_hash {
                        let by = (slot_idx / s_n_qx) * s_band_h;
                        let qx = slot_idx % s_n_qx;
                        let x0 = qx * SUBTILE_W;
                        let cw = (sw - x0).min(SUBTILE_W);
                        let qrect = TileRect {
                            x: x0 as u32,
                            y: by as u32,
                            w: cw as u32,
                            h: s_band_h as u32,
                        };
                        let expected_hash = if has_alpha {
                            unsafe {
                                tile_hash::hash_rect_from_shadow::<true>(
                                    &key,
                                    sh_buf.as_ptr(),
                                    s_stride,
                                    qrect,
                                )
                            }
                        } else {
                            unsafe {
                                tile_hash::hash_rect_from_shadow::<false>(
                                    &key,
                                    sh_buf.as_ptr(),
                                    s_stride,
                                    qrect,
                                )
                            }
                        };
                        let got = scans_slice[slot_idx];
                        assert_eq!(
                            got, expected_hash,
                            "scroll dy={dy} tier={tier:?} slot={slot_idx} has_alpha={has_alpha} cache={cache_non_empty}"
                        );
                        got_scans.push(Some(got));
                    } else {
                        got_scans.push(None);
                    }
                }
                if t_idx == 0 {
                    ref_slots_raw = raw_slots;
                    ref_scans_vec = got_scans;
                    ref_shadow_final = sh_buf;
                } else {
                    assert_eq!(raw_slots, ref_slots_raw, "scroll slots tier={tier:?}");
                    assert_eq!(got_scans, ref_scans_vec, "scroll scans tier={tier:?}");
                    for y in 0..sh {
                        let off = y * s_stride;
                        if has_alpha {
                            assert_eq!(
                                &sh_buf[off..off + sw * 4],
                                &ref_shadow_final[off..off + sw * 4]
                            );
                        } else {
                            for x in 0..sw {
                                assert_eq!(
                                    &sh_buf[off + x * 4..off + x * 4 + 3],
                                    &ref_shadow_final[off + x * 4..off + x * 4 + 3]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn test_partition_tiles_2d_and_thin_band_fallback() {
    let meta = BufferMetadata {
        width: 3840,
        height: 2160,
        stride: 3840 * 4,
        format: BufferFormat::Xrgb8888,
    };
    // Full 4K frame: 15 x 9 = 135 tiles (bottom row clipped to h = 112).
    let (full_subs, full, _) = plan_incremental_scan(&meta, None).unwrap();
    assert_eq!(full_subs.len(), 17);
    assert_eq!(full.len(), 15 * 9);
    assert_matches!(
        full[0],
        BaseScanEntry::Tile2D {
            rect: TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            n_quads: 4,
            ..
        }
    );
    assert_matches!(
        *full.last().unwrap(),
        BaseScanEntry::Tile2D {
            rect: TileRect {
                x: 3584,
                y: 2048,
                w: 256,
                h: 112,
            },
            n_quads: 2,
            ..
        }
    );

    // Partial `< 8`-row bands emit 1 full-width 1D strip each.
    for h in [1u32, 7] {
        let (_, strip, _) = plan_incremental_scan(
            &meta,
            Some(&[RowBand {
                y0: 100,
                y1: 100 + h,
            }]),
        )
        .unwrap();
        assert_eq!(
            strip,
            vec![BaseScanEntry::Strip1D {
                rect: TileRect {
                    x: 0,
                    y: 100,
                    w: 3840,
                    h,
                },
                slot_idx: 0,
            }]
        );
    }

    // Exact `band_h == 8` crosses into 2D `256x8` tiling (15 tiles on 4K).
    let (_, band8, _) =
        plan_incremental_scan(&meta, Some(&[RowBand { y0: 100, y1: 108 }])).unwrap();
    assert_eq!(band8.len(), 15);
    assert_matches!(
        band8[0],
        BaseScanEntry::Tile2D {
            rect: TileRect {
                x: 0,
                y: 100,
                w: 256,
                h: 8,
            },
            n_quads: 2,
            ..
        }
    );

    // Ultra-wide thin strip (`width = 20000, h = 7` -> `140,000 > TILE_PIXELS`) splits cleanly
    // so every tile remains `<= TILE_PIXELS`.
    let wide_meta = BufferMetadata {
        width: 20_000,
        height: 20,
        stride: 20_000 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let (_, wide_strips, _) =
        plan_incremental_scan(&wide_meta, Some(&[RowBand { y0: 0, y1: 7 }])).unwrap();
    assert_eq!(wide_strips.len(), 3);
    assert!(wide_strips.iter().all(
        |t| matches!(t, BaseScanEntry::Strip1D { rect, .. } if rect.checked_pixels().is_ok())
    ));
    assert_eq!(wide_strips.iter().map(|t| t.rect().w).sum::<u32>(), 20_000);

    // Empty bands -> 0 tiles; invalid bands -> Err.
    assert!(
        plan_incremental_scan(&meta, Some(&[]))
            .unwrap()
            .1
            .is_empty()
    );
    for bad_bands in [
        vec![RowBand { y0: 5, y1: 5 }],
        vec![RowBand { y0: 10, y1: 5 }],
        vec![RowBand { y0: 10, y1: 20 }, RowBand { y0: 15, y1: 25 }],
        vec![RowBand { y0: 2150, y1: 2161 }],
    ] {
        assert!(plan_incremental_scan(&meta, Some(&bad_bands)).is_err());
    }

    // Quadrant subdivision across 4-, 2-horizontal-, 2-vertical-, and 1-quadrant shapes.
    let (q4, n4) = tile_quadrants(TileRect {
        x: 256,
        y: 512,
        w: 200,
        h: 150,
    });
    assert_eq!(n4, 4);
    assert_eq!(
        &q4[..n4],
        &[
            TileRect {
                x: 256,
                y: 512,
                w: 128,
                h: 128
            },
            TileRect {
                x: 384,
                y: 512,
                w: 72,
                h: 128
            },
            TileRect {
                x: 256,
                y: 640,
                w: 128,
                h: 22
            },
            TileRect {
                x: 384,
                y: 640,
                w: 72,
                h: 22
            },
        ]
    );
    let (q2h, n2h) = tile_quadrants(TileRect {
        x: 0,
        y: 2048,
        w: 256,
        h: 112,
    });
    assert_eq!(n2h, 2);
    assert_eq!(
        &q2h[..n2h],
        &[
            TileRect {
                x: 0,
                y: 2048,
                w: 128,
                h: 112
            },
            TileRect {
                x: 128,
                y: 2048,
                w: 128,
                h: 112
            },
        ]
    );
    let (q2v, n2v) = tile_quadrants(TileRect {
        x: 1792,
        y: 0,
        w: 128,
        h: 256,
    });
    assert_eq!(n2v, 2);
    assert_eq!(
        &q2v[..n2v],
        &[
            TileRect {
                x: 1792,
                y: 0,
                w: 128,
                h: 128
            },
            TileRect {
                x: 1792,
                y: 128,
                w: 128,
                h: 128
            },
        ]
    );
    let (q1, n1) = tile_quadrants(TileRect {
        x: 1792,
        y: 960,
        w: 128,
        h: 120,
    });
    assert_eq!(n1, 1);
    assert_eq!(
        q1[0],
        TileRect {
            x: 1792,
            y: 960,
            w: 128,
            h: 120
        }
    );
}
#[test]
fn test_compute_partial_row_bands() {
    assert_eq!(compute_partial_row_bands(&[], 3840, 2160), None);
    for (w, h) in [(0, 2160), (-1, 2160), (3840, 0), (3840, -1)] {
        assert_eq!(
            compute_partial_row_bands(&[Rectangle::new(0, 0, 10, 10)], w, h),
            None,
            "expected None for dimensions ({w}, {h})"
        );
    }
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, 3840, 2160)], 3840, 2160),
        None
    );
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, i32::MAX, i32::MAX)], 3840, 2160),
        None
    );
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, 100, 1620)], 3840, 2160),
        None
    );
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, 100, 1619)], 3840, 2160),
        Some(vec![RowBand { y0: 0, y1: 1619 }])
    );
    assert_eq!(
        compute_partial_row_bands(
            &[
                Rectangle::new(10, 500, 50, 40),
                Rectangle::new(-10, -20, 100, 35),
                Rectangle::new(3800, 2150, 100, 30),
                Rectangle::new(0, 540, 20, 10),
                Rectangle::new(0, 510, 20, 20),
            ],
            3840,
            2160,
        ),
        Some(vec![
            RowBand { y0: 0, y1: 15 },
            RowBand { y0: 500, y1: 550 },
            RowBand { y0: 2150, y1: 2160 },
        ])
    );
    for rect in [
        Rectangle::new(-100, -100, 20, 20),
        Rectangle::new(-20, 10, 20, 20),
        Rectangle::new(3840, 10, 20, 20),
        Rectangle::new(10, -20, 20, 20),
        Rectangle::new(10, 2160, 20, 20),
        Rectangle::new(10, 10, 0, 20),
        Rectangle::new(10, 10, 20, -5),
        Rectangle::new(10, 10, -5, 20),
    ] {
        assert_eq!(
            compute_partial_row_bands(&[rect], 3840, 2160),
            Some(Vec::new()),
            "expected empty bands for {rect:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_incremental_quadrant_skip_and_shadow_sync() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };

        for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
            for pad_bytes in [0i32, 16i32] {
                // `400x360` produces:
                // - (0, 0, 256, 256): 4 quadrants (128x128 each)
                // - (256, 0, 144, 256): 4 clipped quadrants (128x128, 16x128, 128x128, 16x128)
                // - (0, 256, 256, 104): 2 horizontal quadrants (128x104, 128x104)
                // - (256, 256, 144, 104): 2 horizontal clipped quadrants (128x104, 16x104)
                let width = 400i32;
                let height = 360i32;
                let stride = width * 4 + pad_bytes;
                let stride_us = stride as usize;
                let vis_bytes = (width * 4) as usize;
                let len = stride_us * height as usize;
                let metadata = BufferMetadata {
                    width,
                    height,
                    stride,
                    format,
                };

                let mut frame = test_vec(len);
                let mut shadow = ShadowBuffer::new();
                let mut client_canvas = AlignedVec::<64>::with_capacity(len);
                client_canvas.resize(len, 0xCC);

                let apply_stream = |streaming: StreamingCompressedTiles,
                                    decomp: &mut ShardingDecompressor,
                                    canvas: &mut [u8]| {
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
                    let validated = ValidatedTileStream::new(rx_stream.unwrap()).unwrap();
                    decompress_and_unfilter_streaming(validated, decomp, canvas, None).unwrap();
                };

                let check_canvas = |canvas: &[u8], expected: &[u8]| {
                    for y in 0..height as usize {
                        let row = y * stride_us;
                        for x in 0..width as usize {
                            let px = row + x * 4;
                            let exp_a = if format == BufferFormat::Xrgb8888 {
                                0xFF
                            } else {
                                expected[px + 3]
                            };
                            assert_eq!(
                                &canvas[px..px + 4],
                                &[expected[px], expected[px + 1], expected[px + 2], exp_a],
                                "pixel ({x},{y}) mismatch (format={format:?}, pad={pad_bytes})"
                            );
                        }
                        assert_eq!(
                            &canvas[row + vis_bytes..row + stride_us],
                            &vec![0xCCu8; pad_bytes as usize][..],
                            "stride padding modified on row {y}"
                        );
                    }
                };

                let set_px = |buf: &mut [u8], x: usize, y: usize, bgr_xor: u8, a_xor: u8| {
                    let off = y * stride_us + x * 4;
                    buf[off] ^= bgr_xor;
                    buf[off + 1] ^= bgr_xor.rotate_left(1);
                    buf[off + 2] ^= bgr_xor.rotate_left(2);
                    buf[off + 3] ^= a_xor;
                };

                // Step 0: Initial full sync populates `shadow` and client canvas.
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    filter_and_compress_full_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&mut shadow),
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 1: Zero-dirty full-frame scan -> returns empty and NEVER calls `on_stream_ready`.
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut called = false;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |_| called = true,
                    );
                    assert!(diff.is_unchanged());
                    assert!(!called);
                }

                // Step 2: Perturbing ONLY the alpha/X byte -> skipped on Xrgb8888,
                // caught as a tight `1x1` crop on Argb8888!
                set_px(&mut frame, 10, 20, 0, 0x55);
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    if format == BufferFormat::Xrgb8888 {
                        assert!(diff.is_unchanged());
                        assert!(streaming.is_none());
                    } else {
                        assert!(diff.copy_rects.is_empty());
                        assert_eq!(diff.dirty_tiles, vec![tr(10, 20, 1, 1)]);
                        apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                    }
                }
                check_canvas(&client_canvas, &frame);

                // Step 3: Scattered single-pixel edits across 4 distinct quadrants
                // emit tight `1x1` cropped rects in raster order.
                set_px(&mut frame, 150, 10, 0x33, 0); // TR of (0,0,256,256)
                set_px(&mut frame, 390, 5, 0x44, 0); // TR of (256,0,144,256)
                set_px(&mut frame, 260, 200, 0x55, 0); // BL of (256,0,144,256)
                set_px(&mut frame, 200, 300, 0x66, 0); // right of (0,256,256,104)
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert!(diff.copy_rects.is_empty());
                    assert_eq!(
                        diff.dirty_tiles,
                        vec![
                            tr(150, 10, 1, 1),
                            tr(390, 5, 1, 1),
                            tr(260, 200, 1, 1),
                            tr(200, 300, 1, 1),
                        ]
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 4: All 4 quadrants exceed the crop threshold in (0,0,256,256)
                // -> coalesces to ONE `256x256` tile! Same for all 2 quadrants in
                // bottom-right (256,256,144,104) -> ONE `144x104` tile!
                for (qx0, qy0, qw, qh) in [
                    (0usize, 0usize, 128usize, 128usize),
                    (128, 0, 128, 128),
                    (0, 128, 128, 128),
                    (128, 128, 128, 128),
                    (256, 256, 128, 104),
                    (384, 256, 16, 104),
                ] {
                    set_px(&mut frame, qx0 + 1, qy0 + 1, 0x11, 0);
                    set_px(&mut frame, qx0 + qw - 2, qy0 + qh - 2, 0x22, 0);
                }
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert!(diff.copy_rects.is_empty());
                    assert_eq!(
                        diff.dirty_tiles,
                        vec![tr(0, 0, 256, 256), tr(256, 256, 144, 104)]
                    );
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 5: `< 8`-row partial band (1D strip): unchanged -> skipped;
                // changed -> emits single 1D strip and updates shadow.
                let thin_band = [RowBand { y0: 40, y1: 43 }];
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&thin_band),
                        &mut shadow,
                        None,
                        compressor,
                        |_| panic!("unchanged 1D strip must not emit stream"),
                    );
                    assert!(diff.is_unchanged());
                }
                set_px(&mut frame, 300, 41, 0x77, 0);
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let mut streaming = None;
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&thin_band),
                        &mut shadow,
                        None,
                        compressor,
                        |s| streaming = Some(s),
                    );
                    assert!(diff.copy_rects.is_empty());
                    assert_eq!(diff.dirty_tiles, vec![tr(0, 40, 400, 3)]);
                    apply_stream(streaming.unwrap(), decompressor, &mut client_canvas);
                }
                check_canvas(&client_canvas, &frame);

                // Step 6: Immediately re-scanning the full frame sees 0 dirty tiles,
                // proving the shadow buffer stayed bit-exact across all edits.
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        |_| panic!("shadow desynchronized after multi-frame edits"),
                    );
                    assert!(diff.is_unchanged());
                }

                // Step 7: Empty bands slice returns empty immediately.
                {
                    let ptr = frame.as_ptr();
                    let bp = unsafe { BufferPointer::new(&ptr, len) };
                    let diff = filter_and_compress_incremental_streaming(
                        bp,
                        ClientId(1),
                        WlSurfaceId(2),
                        metadata,
                        CompressionMode::Lossless,
                        Some(&[]),
                        &mut shadow,
                        None,
                        compressor,
                        |_| panic!("empty bands must not emit stream"),
                    );
                    assert!(diff.is_unchanged());
                }
            }
        }
    });
}
#[test]
fn test_merge_cropped_quad_slots_seams_and_disjoint_safety() {
    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let unk = |x, y, w, h| (tr(x, y, w, h), RectScanMeta::UNKNOWN);
    let solid_a = RectScanMeta {
        solid_px: Some([10, 20, 30, 0xFF]),
        all_opaque: true,
    };
    let solid_b = RectScanMeta {
        solid_px: Some([40, 50, 60, 0xFF]),
        all_opaque: true,
    };
    let opaque = RectScanMeta {
        solid_px: None,
        all_opaque: true,
    };

    // Horizontal seam merge (`128x12 + 128x12 -> 256x12`), combining matching solid metadata.
    let mut g = [
        None,
        None,
        Some((tr(0, 244, 128, 12), solid_a)),
        Some((tr(128, 244, 128, 12), solid_a)),
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(g, [None, None, Some((tr(0, 244, 256, 12), solid_a)), None]);

    // Vertical seam merge (`12x128 + 12x128 -> 12x256`), different solids drop solid_px but keep all_opaque.
    let mut g = [
        None,
        Some((tr(244, 0, 12, 128), solid_a)),
        None,
        Some((tr(244, 128, 12, 128), solid_b)),
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(g, [None, Some((tr(244, 0, 12, 256), opaque)), None, None]);

    // 4-quadrant seam merge across both horizontal and vertical seams; any UNKNOWN degrades conservatively.
    let mut g = [
        Some((tr(0, 118, 128, 10), opaque)),
        Some((tr(128, 118, 128, 10), solid_a)),
        Some((tr(0, 128, 128, 10), solid_a)),
        Some(unk(128, 128, 128, 10)),
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(g, [Some(unk(0, 118, 256, 20)), None, None, None]);

    // Safety invariant: when `TL+TR` merge horizontally and `BL` is cropped
    // while `BR` is `None` (clean / Full / CacheHit), vertical merge MUST
    // NOT fire because merging `TL+TR` with `BL` would overlap `BR`.
    let mut g = [
        Some(unk(0, 118, 128, 10)),
        Some(unk(128, 118, 128, 10)),
        Some(unk(0, 128, 128, 10)),
        None,
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(
        g,
        [
            Some(unk(0, 118, 256, 10)),
            None,
            Some(unk(0, 128, 128, 10)),
            None,
        ]
    );
    let rects: Vec<TileRect> = g
        .into_iter()
        .flatten()
        .map(|(r, _)| r)
        .chain([tr(128, 128, 128, 128)])
        .collect();
    validate_tile_rects(&rects, 256, 256).unwrap();

    // Non-touching gap (`x=124` vs `x=130`) must NOT merge.
    let mut g = [
        Some(unk(0, 10, 124, 12)),
        Some(unk(130, 10, 126, 12)),
        None,
        None,
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(
        g,
        [
            Some(unk(0, 10, 124, 12)),
            Some(unk(130, 10, 126, 12)),
            None,
            None,
        ]
    );

    // Excess bounding-box slack (`128x2 + 128x40` -> union `256x40 = 10240`,
    // sum = `5376`, slack = `4864` >> cap) must NOT merge.
    let mut g = [
        Some(unk(0, 10, 128, 2)),
        Some(unk(128, 10, 128, 40)),
        None,
        None,
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(
        g,
        [
            Some(unk(0, 10, 128, 2)),
            Some(unk(128, 10, 128, 40)),
            None,
            None,
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tight_bbox_crop_odd_shapes_alpha_hybrid_and_cross_tier_parity() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let tiers = arch::Tier::supported_tiers();
        let width = 300usize;
        let height = 280usize;

        for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
            for pad_bytes in [0usize, 16usize] {
                let stride = width * 4 + pad_bytes;
                let len = stride * height;
                let meta = BufferMetadata {
                    width: width as i32,
                    height: height as i32,
                    stride: stride as i32,
                    format,
                };
                let base = test_vec(len);

                // Construct an incremental frame exercising:
                // - Q(0,0): scattered interior multi-pixel edit (`13..=29, 7..=25` -> `17x19` odd bbox)
                // - Q(1,0): single-pixel `1x1` edit at `(191, 43)`
                // - Q(0,1): alpha-only edit at `(55, 177)` (ignored on Xrgb, `1x1` on Argb)
                // - Q(2,1): odd clipped right-edge edit (`259..=298, 140..=145` -> `40x6`)
                let mut edited = base.clone();
                edited[7 * stride + 13 * 4] ^= 0x55;
                edited[25 * stride + 29 * 4 + 2] ^= 0x33;
                edited[43 * stride + 191 * 4 + 1] ^= 0x77;
                edited[177 * stride + 55 * 4 + 3] ^= 0x40;
                edited[140 * stride + 259 * 4] ^= 0x19;
                edited[145 * stride + 298 * 4 + 1] ^= 0x2A;

                let mut expected_rects = vec![tr(13, 7, 17, 19), tr(191, 43, 1, 1)];
                if format == BufferFormat::Argb8888 {
                    expected_rects.push(tr(55, 177, 1, 1));
                }
                expected_rects.push(tr(259, 140, 40, 6));

                let mut ref_shadow = None;
                for &tier in &tiers {
                    let mut shadow = ShadowBuffer::new();
                    let mut canvas = AlignedVec::<64>::with_capacity(len);
                    canvas.resize(len, 0xCC);
                    {
                        let p = base.as_ptr();
                        let bp = unsafe { BufferPointer::new(&p, len) };
                        let mut st = None;
                        filter_and_compress_full_streaming_with_tier(
                            tier,
                            bp,
                            ClientId(1),
                            WlSurfaceId(10),
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut shadow),
                            None,
                            compressor,
                            |s| st = Some(s),
                        );
                        let mut wire = Vec::new();
                        st.unwrap().framed_write(&mut wire).unwrap();
                        let mut rx = None;
                        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                            rx = Some(s);
                            Ok(())
                        })
                        .unwrap();
                        let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
                        decompress_and_unfilter_streaming(
                            validated,
                            decompressor,
                            &mut canvas,
                            None,
                        )
                        .unwrap();
                    }

                    let p = edited.as_ptr();
                    let bp = unsafe { BufferPointer::new(&p, len) };
                    let mut st = None;
                    let diff = filter_and_compress_incremental_streaming_with_tier(
                        tier,
                        bp,
                        ClientId(1),
                        WlSurfaceId(10),
                        meta,
                        CompressionMode::Lossless,
                        None,
                        &mut shadow,
                        None,
                        compressor,
                        FrameHints::default(),
                        |s| st = Some(s),
                    );
                    assert_eq!(
                        diff.dirty_tiles, expected_rects,
                        "cropped rects mismatch tier={tier:?} format={format:?} pad={pad_bytes}"
                    );
                    let mut wire = Vec::new();
                    st.unwrap().framed_write(&mut wire).unwrap();
                    let mut rx = None;
                    CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                        rx = Some(s);
                        Ok(())
                    })
                    .unwrap();
                    let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
                    decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None)
                        .unwrap();
                    assert_canvas_matches_frame(&canvas, &edited, meta, 0xCC);
                    if let Some(prev) = &ref_shadow {
                        assert_eq!(
                            shadow.pixels(),
                            prev,
                            "shadow mismatch across tiers ({tier:?}, {format:?})"
                        );
                    } else {
                        ref_shadow = Some(shadow.into_pixels());
                    }
                }
            }
        }

        // Hybrid mode on odd-sized cropped patches (`17x19` photo -> JPEG,
        // `11x13` photo -> lossless fallback because `< MIN_JPEG_DIM`).
        let h_meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        };
        let h_len = 256 * 256 * 4;
        let mut f0 = vec![0xFFu8; h_len];
        fill_ui_text(&mut f0, 256, tr(0, 0, 256, 256), true);
        let mut f1 = f0.clone();
        fill_smooth_photo(&mut f1, 256, tr(13, 11, 17, 19), 0x80);
        fill_smooth_photo(&mut f1, 256, tr(141, 17, 11, 13), 0xC0);

        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; h_len];
        {
            let p = f0.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, h_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(11),
                h_meta,
                CompressionMode::hybrid_default(),
                Some(&mut shadow),
                None,
                compressor,
                |s| st = Some(s),
            );
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
        }
        {
            let p = f1.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, h_len) };
            let mut st = None;
            let diff = filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(11),
                h_meta,
                CompressionMode::hybrid_default(),
                None,
                &mut shadow,
                None,
                compressor,
                |s| st = Some(s),
            );
            assert_eq!(
                diff.dirty_tiles,
                vec![tr(13, 11, 17, 19), tr(141, 17, 11, 13)]
            );
            let mut wire = Vec::new();
            st.unwrap().framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, None).unwrap();
            // `< MIN_JPEG_DIM` patch (`11x13`) stays strictly lossless, and alpha is
            // bit-exact everywhere including inside the `17x19` JPEG patch.
            assert!(rect_psnr_rgb(&f1, &canvas, 256, tr(141, 17, 11, 13)).is_infinite());
            assert!(rect_psnr_rgb(&f1, &canvas, 256, tr(13, 11, 17, 19)) > 30.0);
            for (i, (got, exp)) in canvas
                .as_chunks::<4>()
                .0
                .iter()
                .zip(f1.as_chunks::<4>().0.iter())
                .enumerate()
            {
                assert_eq!(got[3], exp[3], "hybrid cropped alpha mismatch at px {i}");
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tight_bbox_threshold_gating_and_tile_cache_isolation() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let width = 512usize;
        let height = 256usize;
        let stride = width * 4;
        let len = stride * height;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        let base = test_vec(len);
        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut canvas = vec![0u8; len];

        let apply = |st: StreamingCompressedTiles,
                     decomp: &mut ShardingDecompressor,
                     canvas: &mut [u8],
                     cli: &mut ClientTileCache|
         -> (Vec<TileRect>, Vec<CompressedTile>) {
            let mut wire = Vec::new();
            st.framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let stream = rx.unwrap();
            let rects = stream.header.tile_rects.clone();
            let mut tiles: Vec<CompressedTile> =
                stream.tiles.into_iter().map(Result::unwrap).collect();
            tiles.sort_by_key(|t| t.tile_idx);
            let (tx, ch_rx) = crossbeam_channel::unbounded();
            for t in &tiles {
                tx.send(Ok(t.clone())).unwrap();
            }
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: stream.header,
                tiles: ch_rx,
            })
            .unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            (rects, tiles)
        };

        // 1. Initial full frame seeds the tile cache with 2 `256x256` tiles.
        {
            let p = base.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(20),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_canvas_matches_frame(&canvas, &base, meta, 0);
        }
        let initial_slots = srv.occupied_slots();
        let initial_bytes = srv.used_bytes();
        assert_eq!(initial_slots, 2);

        // 2. Repeated tiny transient edits (`<= 45%`, e.g. `16x20` cursor blinks)
        //    crop tightly and NEVER pollute or evict tile cache slots.
        for step in 1u8..=8 {
            let mut frame = base.clone();
            let cx = 20 + (step as usize) * 8;
            for y in 30..50 {
                for x in cx..cx + 16 {
                    frame[y * stride + x * 4] ^= step.wrapping_mul(17);
                }
            }
            let p = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(20),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            let (rects, tiles) = apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(rects.len(), 1);
            assert!(
                rects[0].w <= 24 && rects[0].h == 20,
                "expected tight crop: {rects:?}"
            );
            assert!(tiles.iter().all(|t| t.cache_put.is_none()));
            assert_eq!(srv.occupied_slots(), initial_slots);
            assert_eq!(srv.used_bytes(), initial_bytes);
            assert_canvas_matches_frame(&canvas, &frame, meta, 0);
        }

        // Reset back to `base`.
        {
            let p = base.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(20),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_canvas_matches_frame(&canvas, &base, meta, 0);
        }

        // 3. Popup-like overlay on tile `(0, 0, 256, 256)`: top half (`y=0..128`)
        //    is `100%` dirty (`Full` -> `CachePut`), while bottom quadrants only
        //    change `28` rows (`21.9% <= 45%`, `3584 px >= 1024` -> cropped
        //    `Uncached` merged to `256x28`, zero cache pollution).
        let mut popup = base.clone();
        for y in 0..156 {
            for x in 0..256 {
                let off = y * stride + x * 4;
                popup[off] ^= 0x6B ^ ((x >> 4) as u8);
                popup[off + 1] ^= 0x3D ^ ((y >> 3) as u8);
            }
        }
        {
            let p = popup.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(20),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            let (rects, tiles) = apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(
                rects,
                vec![
                    tr(0, 0, 128, 128),
                    tr(128, 0, 128, 128),
                    tr(0, 128, 256, 28)
                ]
            );
            assert!(tiles[0].cache_put.is_some());
            assert!(tiles[1].cache_put.is_some());
            assert!(
                tiles[2].cache_put.is_none(),
                "cropped bottom strip must not CachePut"
            );
            assert_canvas_matches_frame(&canvas, &popup, meta, 0);
        }

        // 4. Closing the popup reverts `(0, 0, 256, 256)` back to `base`: all 4
        //    quadrants carry hashes (`2 Full + 2 lookup-hashed Cropped`), so
        //    `PartialTile2D` coalesces them into ONE `256x256` parent `CacheHit`!
        {
            let p = base.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(20),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            let (rects, tiles) = apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(rects, vec![tr(0, 0, 256, 256)]);
            assert_eq!(tiles.len(), 1);
            assert!(matches!(tiles[0].payload, TilePayload::CacheHit(_)));
            assert_canvas_matches_frame(&canvas, &base, meta, 0);
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tight_bbox_scroll_exposed_strip_and_overlay_scrollbar() {
    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };
        let width = 512usize;
        let height = 512usize;
        let sb_w = 12usize;

        for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
            let pad = 16usize;
            let stride = width * 4 + pad;
            let len = stride * height;
            let meta = BufferMetadata {
                width: width as i32,
                height: height as i32,
                stride: stride as i32,
                format,
            };

            // Build a textured scrollable document with a moving 12px right-edge
            // overlay scrollbar thumb.
            let mut doc = vec![0u8; (height + 200) * stride];
            for y in 0..(height + 200) {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    let v = ((x * 13 + y * 29 + (x ^ y) * 7) & 0xFF) as u8;
                    doc[off] = v;
                    doc[off + 1] = v.wrapping_add((y & 0x7F) as u8);
                    doc[off + 2] = v.wrapping_mul(3);
                    doc[off + 3] = if format == BufferFormat::Argb8888 {
                        0xE0 | ((x + y) & 0x1F) as u8
                    } else {
                        0xFF
                    };
                }
            }
            let make_frame = |scroll_y: usize, thumb_y: usize| -> Vec<u8> {
                let mut f = doc[scroll_y * stride..scroll_y * stride + len].to_vec();
                for y in 0..height {
                    let in_thumb = y >= thumb_y && y < thumb_y + 96;
                    for x in (width - sb_w)..width {
                        let off = y * stride + x * 4;
                        f[off..off + 4].copy_from_slice(if in_thumb {
                            &[120, 120, 125, 0xFF]
                        } else {
                            &[230, 230, 232, 0xFF]
                        });
                    }
                }
                f
            };

            let f0 = make_frame(64, 40);
            let f1 = make_frame(88, 64); // dy = -24 exposed strip at bottom + scrollbar moved
            let f2 = make_frame(64, 40); // dy = +24 exposed strip at top + scrollbar restored

            let mut srv = ServerTileCache::new();
            let mut cli = ClientTileCache::new();
            let mut shadow = ShadowBuffer::new();
            let mut canvas = AlignedVec::<64>::with_capacity(len);
            canvas.resize(len, 0xCC);

            let apply = |st: StreamingCompressedTiles,
                         decomp: &mut ShardingDecompressor,
                         canvas: &mut [u8],
                         cli: &mut ClientTileCache|
             -> (Vec<CopyRect>, Vec<TileRect>, Vec<CompressedTile>) {
                let mut wire = Vec::new();
                st.framed_write(&mut wire).unwrap();
                let mut rx = None;
                CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                    rx = Some(s);
                    Ok(())
                })
                .unwrap();
                let stream = rx.unwrap();
                let crs = stream.header.copy_rects.clone();
                let rects = stream.header.tile_rects.clone();
                let tiles: Vec<CompressedTile> =
                    stream.tiles.into_iter().map(Result::unwrap).collect();
                let (tx, ch_rx) = crossbeam_channel::unbounded();
                for t in &tiles {
                    tx.send(Ok(t.clone())).unwrap();
                }
                drop(tx);
                let validated = ValidatedTileStream::new(CompressedTileStream {
                    header: stream.header,
                    tiles: ch_rx,
                })
                .unwrap();
                if !validated.copy_rects().is_empty() {
                    apply_copy_rects_in_place_parallel(
                        canvas,
                        stride,
                        validated.copy_rects(),
                        decomp,
                    );
                }
                decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
                (crs, rects, tiles)
            };

            {
                let p = f0.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st = None;
                filter_and_compress_full_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(21),
                    meta,
                    CompressionMode::Lossless,
                    Some(&mut shadow),
                    Some(&mut srv),
                    compressor,
                    |s| st = Some(s),
                );
                apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
                assert_canvas_matches_frame(&canvas, &f0, meta, 0xCC);
            }
            let slots_after_f0 = srv.occupied_slots();

            // Forward scroll (`dy = -24`) exposes a tight `24`-row bottom strip
            // (merged to `256x24` across horizontal seam) + tight `12`-px
            // scrollbar column without polluting the tile cache.
            {
                let p = f1.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st = None;
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(21),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    compressor,
                    |s| st = Some(s),
                );
                let (crs, rects, tiles) = apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
                assert_eq!(crs.len(), 1, "expected dy=-24 scroll");
                assert_eq!(crs[0].dy(), -24);
                assert!(
                    rects.contains(&tr(0, 488, 256, 24)),
                    "expected merged 256x24 bottom strip in {rects:?}"
                );
                assert!(
                    rects
                        .iter()
                        .any(|r| r.x == (width - sb_w) as u32 && r.w == sb_w as u32),
                    "expected tight 12px scrollbar crop in {rects:?}"
                );
                assert!(
                    tiles.iter().all(|t| t.cache_put.is_none()),
                    "cropped scroll strip/scrollbar must not pollute tile cache"
                );
                assert_eq!(srv.occupied_slots(), slots_after_f0);
                assert_canvas_matches_frame(&canvas, &f1, meta, 0xCC);
            }

            // Reverse scroll (`dy = +24`) restores `f0` bit-exact.
            {
                let p = f2.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st = None;
                filter_and_compress_incremental_streaming(
                    bp,
                    ClientId(1),
                    WlSurfaceId(21),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    compressor,
                    |s| st = Some(s),
                );
                let (crs, rects, _) = apply(st.unwrap(), decompressor, &mut canvas, &mut cli);
                assert_eq!(crs.len(), 1, "expected dy=+24 scroll");
                assert_eq!(crs[0].dy(), 24);
                validate_tile_rects(&rects, width as u32, height as u32).unwrap();
                assert_canvas_matches_frame(&canvas, &f2, meta, 0xCC);
            }
        }
    });
}
#[test]
fn test_phase_ab_work_steal_partition_and_partial_wake() {
    for &p in &[1usize, 2, 3, 4, 8, 16, 64] {
        for &total in &[0usize, 1, 2, 7, 15, 16, 17, 30, 64, 135, 510, 600] {
            let mut cursor = 0usize;
            let mut buckets = Vec::with_capacity(p);
            for w in 0..p {
                let (start, end) = contiguous_slice(total, p, w);
                assert_eq!(start, cursor, "gap/overlap for total={total} p={p} w={w}");
                assert!(start <= end && end <= total);
                let len = end - start;
                let base = total / p;
                assert!(len == base || len == base + 1);
                buckets.push(WorkBucket::new(start, end));
                cursor = end;
            }
            assert_eq!(cursor, total);

            // Even-sized slices come before odd-sized slices when `base` is
            // even or when `base` is odd and `rem > 0`, keeping `256`-px
            // tile pairs `(2k, 2k+1)` together whenever `total >= 2`.
            if total >= 2 && (total / p) >= 2 && (total / p).is_multiple_of(2) {
                let (s0, e0) = contiguous_slice(total, p, 0);
                assert!((e0 - s0).is_multiple_of(2));
            }

            // Partial worker wake subset: only a subset of workers runs
            // (e.g. inline worker `0` plus at most 2 arbitrary workers),
            // and every task `0..total` must still be claimed exactly once.
            let active: Vec<usize> = if p == 1 {
                vec![0]
            } else if p <= 4 {
                vec![0, p - 1]
            } else {
                vec![0, p / 3, p - 1]
            };
            let mut seen = vec![0u32; total];
            let mut iters: Vec<WorkStealIter<'_>> = active
                .iter()
                .map(|&w| WorkStealIter::new(&buckets, w))
                .collect();
            // Interleave claims round-robin across the partial active set.
            loop {
                let mut any = false;
                for iter in &mut iters {
                    if let Some(idx) = iter.next_idx() {
                        seen[idx] += 1;
                        any = true;
                    }
                }
                if !any {
                    break;
                }
            }
            assert!(
                seen.iter().all(|&c| c == 1),
                "exact-once violated for total={total} p={p}: {seen:?}"
            );
        }
    }
}

#[test]
fn test_phase_b_owner_non_scroll_full_partial_and_clamping() {
    let meta = BufferMetadata {
        width: 512,
        height: 512,
        stride: 512 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let (sub_bands, _, _) = plan_incremental_scan(&meta, None).unwrap();
    assert_eq!(sub_bands.len(), 4);
    let owners = [0u8, 1, 2, 99];
    // `256`-tall tiles alternate top/bottom sub-band across odd/even `x / TILE_W`.
    let r_even = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let r_odd = TileRect {
        x: 256,
        y: 0,
        w: 256,
        h: 256,
    };
    assert_eq!(
        phase_b_owner_non_scroll(&sub_bands, &owners, r_even, true, 4),
        0
    );
    assert_eq!(
        phase_b_owner_non_scroll(&sub_bands, &owners, r_odd, true, 4),
        1
    );
    // Out-of-range owner clamps cleanly to `p - 1`.
    let r_bottom = TileRect {
        x: 0,
        y: 384,
        w: 128,
        h: 128,
    };
    assert_eq!(
        phase_b_owner_non_scroll(&sub_bands, &owners, r_bottom, true, 4),
        3
    );

    // Full-frame 2D entry owners map both `256x256` parents and split `128x128` quadrants
    // back to the enclosing Phase-A entry owner.
    assert_eq!(phase_b_owner_full_entry(&owners, 0, r_even, 2, true, 4), 0);
    assert_eq!(phase_b_owner_full_entry(&owners, 1, r_odd, 2, true, 4), 1);
    assert_eq!(
        phase_b_owner_full_entry(
            &owners,
            99,
            TileRect {
                x: 384,
                y: 384,
                w: 128,
                h: 128,
            },
            2,
            true,
            4,
        ),
        3
    );
    assert_eq!(
        phase_b_owner_full_entry(&owners, 2, r_bottom, 2, false, 4),
        2
    );

    // Partial `RowBand`s mixing `Strip1D` and `RowBand2D`.
    let bands = [RowBand { y0: 4, y1: 6 }, RowBand { y0: 128, y1: 260 }];
    let (p_subs, _, _) = plan_incremental_scan(&meta, Some(&bands)).unwrap();
    let p_owners: Vec<u8> = (0..p_subs.len()).map(|i| (i % 4) as u8).collect();
    assert_eq!(
        sub_band_idx_for_rect(
            &p_subs,
            TileRect {
                x: 0,
                y: 4,
                w: 512,
                h: 2,
            },
            false,
        ),
        0,
    );
    let mid_idx = sub_band_idx_for_rect(
        &p_subs,
        TileRect {
            x: 0,
            y: 256,
            w: 128,
            h: 4,
        },
        false,
    );
    assert_eq!(mid_idx, p_subs.len() - 1);
    assert_eq!(
        phase_b_owner_non_scroll(
            &p_subs,
            &p_owners,
            TileRect {
                x: 0,
                y: 256,
                w: 128,
                h: 4,
            },
            false,
            4,
        ),
        mid_idx % 4,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_phase_ab_affinity_multithreaded_incremental_parity() {
    // Exercises:
    // 1) tiny edit (`n_encode < PHASE_B_AFFINITY_MIN_ENCODE`, fallback path),
    // 2) partial-wake affinity (`PHASE_B_AFFINITY_MIN_ENCODE <= n_tiles < p`),
    // 3) full multi-band affinity (`n_tiles >= p`, Lossless & Hybrid, with cache),
    // 4) heap-spilled `home_tiles` (`n_tiles > STACK_HOME_TILES_CAP`) and
    //    heap-spilled `phase_a_owners` (`n_sub > MAX_STACK_OWNERS`).
    let mut comp_1t = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp_mt = ShardingCompressor::new(NonZeroUsize::new(12).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();

    let w = 1024usize;
    let h = 1024usize;
    let stride = w * 4;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut base = vec![0u8; h * stride];
    for y in 0..h {
        for x in 0..w {
            let off = y * stride + x * 4;
            base[off] = (x.wrapping_mul(7) ^ y.wrapping_mul(3)) as u8;
            base[off + 1] = (y.wrapping_mul(11) ^ (x >> 1)) as u8;
            base[off + 2] = (x.wrapping_add(y).wrapping_mul(5)) as u8;
            base[off + 3] = 0xFF;
        }
    }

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

    // Case 1 (2 dirty quadrants -> fallback), Case 2 (10 dirty quadrants ->
    // partial wake with p=12), Case 3 (all 64 quadrants dirty -> full affinity).
    let dirty_quad_counts = [2usize, 10, 64];
    for &mode in &[
        CompressionMode::Lossless,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        },
    ] {
        for &n_dirty in &dirty_quad_counts {
            let mut f1 = base.clone();
            let n_qx = w / SUBTILE_W;
            for q in 0..n_dirty {
                let qx = q % n_qx;
                let qy = q / n_qx;
                for dy in 0..16 {
                    for dx in 0..16 {
                        let y = qy * SUBTILE_H + dy * 4;
                        let x = qx * SUBTILE_W + dx * 4;
                        let off = y * stride + x * 4;
                        f1[off] ^= 0x5A;
                        f1[off + 1] ^= 0xA5;
                        f1[off + 2] ^= 0x3C;
                    }
                }
            }

            let mut run = |comp: &mut ShardingCompressor| {
                let mut shadow = ShadowBuffer::new();
                let mut srv = ServerTileCache::new();
                let mut cli = ClientTileCache::new();
                let mut out = vec![0u8; base.len()];
                let p0 = base.as_ptr();
                let bp0 = unsafe { BufferPointer::new(&p0, base.len()) };
                let mut s0 = None;
                filter_and_compress_full_streaming(
                    bp0,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    mode,
                    Some(&mut shadow),
                    Some(&mut srv),
                    comp,
                    |s| s0 = Some(s),
                );
                let mut w0 = Vec::new();
                s0.unwrap().framed_write(&mut w0).unwrap();
                decompress_and_unfilter_streaming(
                    read_stream(&w0),
                    &mut decomp,
                    &mut out,
                    Some(&mut cli),
                )
                .unwrap();

                let p1 = f1.as_ptr();
                let bp1 = unsafe { BufferPointer::new(&p1, f1.len()) };
                let mut s1 = None;
                let res = filter_and_compress_incremental_streaming(
                    bp1,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    mode,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    comp,
                    |s| s1 = Some(s),
                );
                let mut w1 = Vec::new();
                s1.unwrap().framed_write(&mut w1).unwrap();
                decompress_and_unfilter_streaming(
                    read_stream(&w1),
                    &mut decomp,
                    &mut out,
                    Some(&mut cli),
                )
                .unwrap();
                assert_eq!(shadow.pixels(), f1.as_slice());
                if mode == CompressionMode::Lossless {
                    assert_eq!(out, f1);
                }
                (res.dirty_tiles, out, srv.occupied_slots())
            };

            let (rects_1t, out_1t, slots_1t) = run(&mut comp_1t);
            let (rects_mt, out_mt, slots_mt) = run(&mut comp_mt);
            assert_eq!(
                rects_mt, rects_1t,
                "rects mismatch n_dirty={n_dirty} {mode:?}"
            );
            assert_eq!(
                out_mt, out_1t,
                "decoded pixels mismatch n_dirty={n_dirty} {mode:?}"
            );
            assert_eq!(
                slots_mt, slots_1t,
                "slots mismatch n_dirty={n_dirty} {mode:?}"
            );
        }
    }

    // Case 4: heap-spill paths (`n_sub > MAX_STACK_OWNERS` AND
    // `dirty_tiles.len() > STACK_HOME_TILES_CAP`).
    let tall_w = 1024usize;
    let tall_h = (MAX_STACK_OWNERS + 2) * SUBTILE_H; // 66 sub-bands, 66*8 = 528 quadrants
    let tall_stride = tall_w * 4;
    let tall_meta = BufferMetadata {
        width: tall_w as i32,
        height: tall_h as i32,
        stride: tall_stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut shadow = ShadowBuffer::from_pixels(vec![0u8; tall_h * tall_stride]);
    let mut tall_f1 = shadow.pixels().to_vec();
    // Flip one pixel per quadrant so all 528 quadrants emit cropped tiles
    // (`528 > STACK_HOME_TILES_CAP = 512`), forcing both heap spills.
    for qy in 0..(tall_h / SUBTILE_H) {
        for qx in 0..(tall_w / SUBTILE_W) {
            let y = qy * SUBTILE_H + 10;
            let x = qx * SUBTILE_W + 10;
            let off = y * tall_stride + x * 4;
            tall_f1[off] = 0x77;
            tall_f1[off + 3] = 0xFF;
        }
    }
    let p_tall = tall_f1.as_ptr();
    let bp_tall = unsafe { BufferPointer::new(&p_tall, tall_f1.len()) };
    let mut stream = None;
    let res = filter_and_compress_incremental_streaming(
        bp_tall,
        ClientId(1),
        WlSurfaceId(2),
        tall_meta,
        CompressionMode::Lossless,
        None,
        &mut shadow,
        None,
        &mut comp_mt,
        |s| stream = Some(s),
    );
    assert!(
        res.dirty_tiles.len() > STACK_HOME_TILES_CAP,
        "expected > {} cropped tiles, got {}",
        STACK_HOME_TILES_CAP,
        res.dirty_tiles.len(),
    );
    let mut wire = Vec::new();
    stream.unwrap().framed_write(&mut wire).unwrap();
    let mut out = vec![0u8; tall_f1.len()];
    decompress_and_unfilter_streaming(read_stream(&wire), &mut decomp, &mut out, None).unwrap();
    assert_eq!(shadow.pixels(), tall_f1.as_slice());
    assert_eq!(out, tall_f1);
}

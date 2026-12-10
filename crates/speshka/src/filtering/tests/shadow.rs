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
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use super::assert_canvas_matches_frame;
use super::make_textured_document;
use super::test_vec;
use super::with_test_codec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::ClientTileCache;
use crate::filtering::FrameHints;
use crate::filtering::MIN_DORMANT_COMPRESS_BYTES;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rects_in_place;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::decompress_cache_puts_only;
use crate::filtering::encode::filter_and_compress_full_streaming_with_tier;
use crate::filtering::encode::filter_and_compress_incremental_streaming_impl;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::MOTION_BYPASS_STREAK_THRESHOLD;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::phase_a::copy_and_scan_rect_to_shadow_with;
use crate::filtering::phase_a::copy_rect_to_shadow;
use crate::filtering::phase_a::diff_and_update_strip_with;
use crate::filtering::phase_a::parallel_compress_chunks_with;
use crate::filtering::phase_a::parallel_decompress_chunks_uninit_with;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::zero_shadow_row_padding;
use crate::filtering::scroll;
use crate::filtering::select_and_filter_row;
use crate::filtering::tile_cache;
use crate::filtering::tile_cache::SlotScans;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::format::AlphaChannel;
use crate::format::BufferFormat;
use crate::format::BufferMetadata;
use crate::format::CacheHitRef;
use crate::format::CachePut;
use crate::format::CompressedTile;
use crate::format::CompressedTileStream;
use crate::format::CompressionMode;
use crate::format::JpegQuality;
use crate::format::JpegSubsamp;
use crate::format::LeafPayload;
use crate::format::RawBufferHeader;
use crate::format::RowBand;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::StreamingCompressedTiles;
use crate::format::TileCacheConfig;
use crate::format::TilePayload;
use crate::format::TileRect;
use crate::prelude::*;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::WorkerPool;
use crate::vec4u8::Vec4u8;

struct TestDiffStrip<'a, const HAS_ALPHA: bool> {
    src: ImagePointer<'a, Vec4u8>,
    shadow: DisjointImageMut<'a, u8>,
    rect: TileRect,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for TestDiffStrip<'_, HAS_ALPHA> {
    type Output = bool;

    unsafe fn call<K: RowKernel>(self, kernel: K) -> bool {
        // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
        unsafe {
            diff_and_update_strip_with::<K, HAS_ALPHA>(kernel, self.src, self.shadow, self.rect)
        }
    }
}

struct TestDiffRowBand2d<'a, const HAS_ALPHA: bool> {
    ctx: ActiveRowBandCtx<'a>,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for TestDiffRowBand2d<'_, HAS_ALPHA> {
    type Output = ();

    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `diff_and_update_row_band_2d` invariants.
        unsafe {
            kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&self.ctx);
        }
    }
}

struct TestScreenRowBand2d<'a, const HAS_ALPHA: bool> {
    ctx: ActiveRowBandCtx<'a>,
    scans: &'a SlotScans,
    prev_hashes: &'a mut [tile_hash::TileHash],
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for TestScreenRowBand2d<'_, HAS_ALPHA> {
    type Output = bool;

    unsafe fn call<K: RowKernel>(self, kernel: K) -> bool {
        // SAFETY: Caller upholds `screen_and_diff_row_band_2d` invariants.
        unsafe {
            kernel.screen_and_diff_row_band_2d::<HAS_ALPHA>(&self.ctx, self.scans, self.prev_hashes)
        }
    }
}

unsafe fn dispatch_diff_strip<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) -> bool {
    // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
    unsafe { tier.dispatch_unsafe(TestDiffStrip::<HAS_ALPHA> { src, shadow, rect }) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_diff_row_band_2d<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    stride: usize,
    y0: usize,
    y1: usize,
    dirty_slots: &[AtomicU32],
) {
    let ctx = ActiveRowBandCtx {
        data,
        src,
        shadow,
        stride,
        y0,
        y1,
        slot_base: 0,
        dirty_slots,
        slot_scans: None,
        cache_non_empty: false,
    };
    // SAFETY: Caller upholds `diff_and_update_row_band_2d` invariants.
    unsafe {
        tier.dispatch_unsafe(TestDiffRowBand2d::<HAS_ALPHA> { ctx });
    }
}

#[test]
fn test_shadow_diff_and_copy_miri_safe() {
    // Exercises `copy_rect_to_shadow`, `diff_and_update_strip`, and
    // `diff_and_update_row_band_2d` across every compiled, host-supported
    // tier (both packed and padded strides, partial-dirty and bulk-all-dirty
    // fast paths, Xrgb vs Argb).
    for tier in arch::Tier::supported_tiers() {
        for pad_bytes in [0usize, 12usize] {
            let width = 160usize;
            let height = 20usize;
            let stride = width * 4 + pad_bytes;
            let stride_px = stride / 4;
            let len = stride * height;

            let mut src = test_vec(len);
            let mut shadow = vec![0xAAu8; len];

            let rect_band = TileRect {
                x: 0,
                y: 0,
                w: width as u32,
                h: 12,
            };
            let rect_strip = TileRect {
                x: 0,
                y: 12,
                w: width as u32,
                h: 4,
            };

            {
                let src_ptr = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this scope.
                let bp = unsafe { BufferPointer::new(&src_ptr, len) };
                // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
                let aos = unsafe { bp.cast::<Vec4u8>() };
                let src_img = ImagePointer::new(aos, width, height, stride_px);
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: Single-threaded test owns `shadow`; `copy_rect_to_shadow` only writes initialized bytes.
                unsafe {
                    copy_rect_to_shadow(bp, shadow_rows.as_uninit(), stride, rect_band);
                    copy_rect_to_shadow(bp, shadow_rows.as_uninit(), stride, rect_strip);
                    assert!(!dispatch_diff_strip::<true>(
                        tier,
                        src_img,
                        shadow_rows,
                        rect_strip
                    ));
                    assert!(!dispatch_diff_strip::<false>(
                        tier,
                        src_img,
                        shadow_rows,
                        rect_strip
                    ));
                }
            }

            // Flip only byte 3 (X/alpha) in quadrant 0 of `[0..12)` -> ignored
            // on Xrgb, caught as tight `1x1` crop on Argb.
            let a_off = 5 * stride + 10 * 4 + 3;
            src[a_off] ^= 0xFF;
            let slots_xrgb = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            {
                let src_ptr = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this scope.
                let bp = unsafe { BufferPointer::new(&src_ptr, len) };
                // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
                let aos = unsafe { bp.cast::<Vec4u8>() };
                let src_img = ImagePointer::new(aos, width, height, stride_px);
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: Single-threaded test owns `[0, 12)` in `shadow`.
                unsafe {
                    dispatch_diff_row_band_2d::<false>(
                        tier,
                        bp,
                        src_img,
                        shadow_rows,
                        stride,
                        0,
                        12,
                        &slots_xrgb,
                    );
                }
            }
            assert_eq!(
                SlotDirty::decode(slots_xrgb[0].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_eq!(
                SlotDirty::decode(slots_xrgb[1].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_ne!(shadow[a_off], src[a_off]);

            let slots_argb = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            {
                let src_ptr = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this scope.
                let bp = unsafe { BufferPointer::new(&src_ptr, len) };
                // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
                let aos = unsafe { bp.cast::<Vec4u8>() };
                let src_img = ImagePointer::new(aos, width, height, stride_px);
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: Single-threaded test owns `[0, 12)` in `shadow`.
                unsafe {
                    dispatch_diff_row_band_2d::<true>(
                        tier,
                        bp,
                        src_img,
                        shadow_rows,
                        stride,
                        0,
                        12,
                        &slots_argb,
                    );
                }
            }
            assert_eq!(
                SlotDirty::decode(slots_argb[0].load(Ordering::Relaxed)),
                SlotDirty::Cropped {
                    min_x: 10,
                    max_x: 11,
                    min_y: 5,
                    max_y: 6,
                    has_quad_hash: false,
                }
            );
            assert_eq!(
                SlotDirty::decode(slots_argb[1].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_eq!(shadow[a_off], src[a_off]);

            // Flip RGB across wide spans in BOTH quadrants (`> 40%` of each
            // quadrant's `12`-row height) to exercise the all-quadrants-full
            // bulk copy fast path.
            for y in 0..8usize {
                src[y * stride + 2 * 4] ^= 0x11;
                src[y * stride + 120 * 4] ^= 0x11;
                src[y * stride + 130 * 4] ^= 0x22;
                src[y * stride + 158 * 4] ^= 0x22;
            }
            let q0_off = 2 * 4;
            let q1_off = 130 * 4;
            let last_off = 11 * stride + 150 * 4;
            src[last_off] ^= 0x33;
            let slots_all = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            {
                let src_ptr = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this scope.
                let bp = unsafe { BufferPointer::new(&src_ptr, len) };
                // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
                let aos = unsafe { bp.cast::<Vec4u8>() };
                let src_img = ImagePointer::new(aos, width, height, stride_px);
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: Single-threaded test owns `[0, 12)` in `shadow`.
                unsafe {
                    dispatch_diff_row_band_2d::<false>(
                        tier,
                        bp,
                        src_img,
                        shadow_rows,
                        stride,
                        0,
                        12,
                        &slots_all,
                    );
                }
            }
            assert_eq!(
                SlotDirty::decode(slots_all[0].load(Ordering::Relaxed)),
                SlotDirty::Full
            );
            assert_eq!(
                SlotDirty::decode(slots_all[1].load(Ordering::Relaxed)),
                SlotDirty::Full
            );
            assert_eq!(shadow[q0_off], src[q0_off]);
            assert_eq!(shadow[q1_off], src[q1_off]);
            assert_eq!(shadow[last_off], src[last_off]);

            // Flip RGB in `rect_strip` (row 13 + trailing row 15).
            let strip_off = 13 * stride + 150 * 4;
            let strip_last = 15 * stride + 10 * 4;
            src[strip_off] ^= 0x5A;
            src[strip_last] ^= 0x3C;
            {
                let src_ptr = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this scope.
                let bp = unsafe { BufferPointer::new(&src_ptr, len) };
                // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
                let aos = unsafe { bp.cast::<Vec4u8>() };
                let src_img = ImagePointer::new(aos, width, height, stride_px);
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: Single-threaded test owns `rect_strip` in `shadow`.
                unsafe {
                    assert!(dispatch_diff_strip::<false>(
                        tier,
                        src_img,
                        shadow_rows,
                        rect_strip
                    ));
                }
            }
            assert_eq!(shadow[strip_off], src[strip_off]);
            assert_eq!(shadow[strip_last], src[strip_last]);

            // Stride padding on every row must stay untouched (`0xAA`).
            if pad_bytes > 0 {
                for y in 0..height {
                    assert_eq!(
                        &shadow[y * stride + width * 4..(y + 1) * stride],
                        &vec![0xAAu8; pad_bytes][..]
                    );
                }
            }
        }
    }
}
#[test]
fn test_uninit_shadow_slot_and_row_scratch_miri_safe() {
    // 1. Uninitialized shadow spare-capacity population across packed and
    //    padded strides (`Strip1D` and `Tile2D` partitions).
    let shadow_dims: &[(usize, usize)] = if cfg!(miri) {
        &[(140, 5), (140, 12)]
    } else {
        &[(300, 5), (300, 20)]
    };
    for &(width, height) in shadow_dims {
        for pad_bytes in [0usize, 12usize] {
            let width_bytes = width * 4;
            let stride = width_bytes + pad_bytes;
            let byte_len = height * stride;
            let src = test_vec(byte_len);
            let src_ptr = src.as_ptr();
            let bp = unsafe { BufferPointer::new(&src_ptr, byte_len) };

            let meta = BufferMetadata {
                width: width as i32,
                height: height as i32,
                stride: stride as i32,
                format: BufferFormat::Argb8888,
            };
            let (_, base_entries, _) = plan_incremental_scan(&meta, None).unwrap();

            let mut shadow = Vec::with_capacity(byte_len);
            {
                let shadow_rows = DisjointImageMut::from_uninit_slice(
                    &mut shadow.spare_capacity_mut()[..byte_len],
                    stride,
                );
                for entry in &base_entries {
                    let rect = entry.rect();
                    // SAFETY: `base_entries` partitions `[0, width) x [0, height)`
                    // strictly in-bounds and disjointly.
                    unsafe {
                        copy_rect_to_shadow(bp, shadow_rows, stride, rect);
                        zero_shadow_row_padding(shadow_rows, width_bytes, rect);
                    }
                }
            }
            // SAFETY: Every pixel byte and right-edge stride padding byte
            // in `0..byte_len` was initialized above.
            unsafe { shadow.set_len(byte_len) };

            for y in 0..height {
                let row = y * stride;
                assert_eq!(
                    &shadow[row..row + width_bytes],
                    &src[row..row + width_bytes],
                    "pixel mismatch at row {y} ({width}x{height}, pad={pad_bytes})"
                );
                assert_eq!(
                    &shadow[row + width_bytes..row + stride],
                    &vec![0u8; pad_bytes][..],
                    "stride padding not zeroed at row {y} ({width}x{height}, pad={pad_bytes})"
                );
            }
        }
    }

    // 2. `ClientTileCache` L2 commit + L2->L1 uninit promote + finalize +
    //    failed-promote rollback under Miri.
    let mut cli = ClientTileCache::new();
    let rect = TileRect {
        x: 16,
        y: 8,
        w: 12,
        h: 6,
    };
    let px = Vec4u8(0x11, 0x22, 0x33, 0xFF);
    let dummy_l1_payload = || {
        TilePayload::Leaf(LeafPayload::Jpeg {
            quality: JpegQuality::DEFAULT,
            data: vec![0xFF, 0xD8, 0xFF, 0xD9],
            alpha: AlphaChannel::Omitted,
        })
    };
    let put_payload = dummy_l1_payload();
    let l2_bytes = put_payload.l2_cached_bytes();
    cli.commit_frame_s3fifo(
        &[],
        vec![Some(tile_cache::FramePut {
            put: CachePut::small(3),
            rect,
            payload: put_payload,
        })],
        false,
    )
    .unwrap();
    assert_eq!(cli.occupied_slots(), 1);
    assert_eq!(cli.used_bytes(), l2_bytes);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);

    // Prepare Step-2 L2->L1 promotion for slot 3 and write into its uninit L1 buffer.
    let hit_raw = CacheHitRef {
        slot_id: 3,
        region: crate::format::CacheHitRegion::Full,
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
        // SAFETY: Single-threaded exclusive ownership of `job.l1_idx`.
        let mut claimed = unsafe { sync_l1.claim_l1_slot(0, job) };
        {
            let mut slot_view = claimed.pixels_spare_view_mut();
            for ry in 0..slot_view.height() {
                let row = slot_view.row_mut(ry);
                // SAFETY: `STREAM = false` has no alignment requirement.
                unsafe { ScalarKernel.splat_row::<false>(row, px) };
            }
        }
        // SAFETY: All `12 * 6` pixels were initialized above.
        let committed = unsafe { claimed.commit() };
        assert_eq!(committed.len(), (rect.w * rect.h) as usize);
        assert!(committed.iter().all(|&p| p == px));
    }
    cli.finalize_step2_promotions(&plan.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), (rect.w * rect.h * 4) as usize);
    let (ptr_before, cap_before) = cli.l1_slot_buf_info(3).unwrap();
    assert!(cap_before >= (rect.w * rect.h) as usize);

    // In-band reset preserves L1 capacity; `clear()` releases it.
    cli.apply_header_ops(Some(TileCacheConfig::DEFAULT))
        .unwrap();
    assert_eq!(cli.occupied_slots(), 0);
    assert_eq!(cli.used_bytes(), 0);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_capacity_bytes(), cap_before * 4);
    assert!(!ptr_before.is_null());
    cli.clear();
    assert_eq!(cli.l1_capacity_bytes(), 0);

    // `SlotScans::as_slice` zero-copy read after writes under Miri.
    let mut scans = SlotScans::new(3, tile_hash::TileHashKey::from_seed(42));
    let sample = tile_hash::TileHashResult {
        hash: [7u8; 16],
        meta: RectScanMeta {
            solid_px: Some([1, 2, 3, 0xFF]),
            all_opaque: true,
        },
    };
    // SAFETY: Exclusive single-threaded write to slot 1.
    unsafe { scans.write(1, sample) };
    assert_eq!(scans.as_slice()[1], sample);

    // Failed Step-2 promote (uncommitted `occupied == false`) rolls back cleanly.
    cli.commit_frame_s3fifo(
        &[],
        vec![Some(tile_cache::FramePut {
            put: CachePut::small(3),
            rect,
            payload: dummy_l1_payload(),
        })],
        false,
    )
    .unwrap();
    let plan_err = cli
        .prepare_step2_hits(&hit_refs, &[rect], &[], false)
        .unwrap();
    assert_eq!(plan_err.l1_promote_jobs.len(), 1);
    {
        let (sync_l1, _) = cli.step2_views();
        let job_err = plan_err.l1_promote_jobs[0];
        // SAFETY: Single-threaded exclusive ownership of `job_err.l1_idx`.
        let _claimed = unsafe { sync_l1.claim_l1_slot(0, job_err) };
        // Dropping `_claimed` without calling `commit` simulates a decode error
        // and automatically invalidates and releases the L1 slot.
    }
    cli.finalize_step2_promotions(&plan_err.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);
    assert_eq!(cli.l1_slot_buf_info(3), None);

    // 3. `select_and_filter_row` across short cropped (`tw < 256`),
    //    full `256`, and wide 1D strip (`tw > 256`).
    for tw in [1usize, 7, 16, 128, 256, 300] {
        let row_b = tw * 3;
        let row0 = test_vec(row_b);
        let row1: Vec<u8> = row0
            .iter()
            .enumerate()
            .map(|(i, &b)| b.wrapping_add(((i % 7) as u8).wrapping_sub(3)))
            .collect();
        let mut filt0 = vec![0u8; row_b];
        let mut filt1 = vec![0u8; row_b];
        let p0 = select_and_filter_row(ScalarKernel, 0, &row0, &[], &mut filt0);
        assert!(p0 < 2, "row 0 predictor must be None or Sub, got {p0}");
        let p1 = select_and_filter_row(ScalarKernel, 1, &row1, &row0, &mut filt1);

        let mut dec0 = vec![0u8; row_b];
        match p0 {
            0 => dec0.copy_from_slice(&filt0),
            1 => ScalarKernel.row_sub3_inverse(&filt0, &mut dec0),
            _ => unreachable!(),
        }
        assert_eq!(dec0, row0, "row 0 roundtrip failed for tw={tw}");

        let mut dec1 = vec![0u8; row_b];
        match p1 {
            0 => dec1.copy_from_slice(&filt1),
            1 => ScalarKernel.row_sub3_inverse(&filt1, &mut dec1),
            2 => ScalarKernel.row_up_inverse(&filt1, &dec0, &mut dec1),
            _ => ScalarKernel.row_subup3_inverse(&filt1, &dec0, &mut dec1),
        }
        assert_eq!(dec1, row1, "row 1 roundtrip failed for tw={tw}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_uninit_shadow_full_frame_and_puts_only_soundness() {
    with_test_codec(|compressor, decompressor| {
        let assert_shadow_exact =
            |shadow: &[u8], src: &[u8], width: usize, height: usize, stride: usize, ctx: &str| {
                let width_bytes = width * 4;
                let pad_bytes = stride - width_bytes;
                assert_eq!(shadow.len(), height * stride, "shadow len mismatch ({ctx})");
                for y in 0..height {
                    let row = y * stride;
                    assert_eq!(
                        &shadow[row..row + width_bytes],
                        &src[row..row + width_bytes],
                        "shadow pixel mismatch row {y} ({ctx})"
                    );
                    if pad_bytes > 0 {
                        assert_eq!(
                            &shadow[row + width_bytes..row + stride],
                            &vec![0u8; pad_bytes][..],
                            "shadow padding not zeroed row {y} ({ctx})"
                        );
                    }
                }
            };

        let decode_stream = |st: StreamingCompressedTiles,
                             decomp: &mut ShardingDecompressor,
                             canvas: &mut [u8],
                             cli: Option<&mut ClientTileCache>| {
            let mut wire = Vec::new();
            st.framed_write(&mut wire).unwrap();
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, cli).unwrap();
        };

        // 1. Uninit shadow full frame across tightly packed and padded strides,
        //    `Strip1D` (`300x5`) and multi-tile `Tile2D` (`300x270`), both
        //    formats, cold-fill / warm-2-pass / no-cache, and early receiver drop.
        for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
            for (width, height) in [(300usize, 5usize), (300usize, 270usize)] {
                for pad_bytes in [0usize, 16usize] {
                    let stride = width * 4 + pad_bytes;
                    let byte_len = height * stride;
                    let meta = BufferMetadata {
                        width: width as i32,
                        height: height as i32,
                        stride: stride as i32,
                        format,
                    };
                    let frame_a = test_vec(byte_len);
                    let frame_b: Vec<u8> = frame_a.iter().map(|&b| b ^ 0x5A).collect();
                    let mut canvas = vec![0xCCu8; byte_len];

                    // (a) `tile_cache = Some` cold-fill (fresh empty shadow).
                    let mut srv = ServerTileCache::new();
                    let mut cli = ClientTileCache::new();
                    let mut shadow = ShadowBuffer::new();
                    {
                        let ptr = frame_a.as_ptr();
                        let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
                        let mut st = None;
                        filter_and_compress_full_streaming(
                            bp,
                            1,
                            1,
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut shadow),
                            Some(&mut srv),
                            compressor,
                            |s| st = Some(s),
                        );
                        decode_stream(st.unwrap(), decompressor, &mut canvas, Some(&mut cli));
                    }
                    assert_shadow_exact(
                        shadow.pixels(),
                        &frame_a,
                        width,
                        height,
                        stride,
                        "cold_fill",
                    );
                    assert_canvas_matches_frame(&canvas, &frame_a, meta, 0xCC);
                    assert!(srv.occupied_slots() > 0);

                    // (b) `tile_cache = Some` warm 2-pass with oversized sentinel shadow
                    //     (verifies shrink + zeroed padding with no stale `0xDD` bytes).
                    let mut oversized_shadow =
                        ShadowBuffer::from_pixels(vec![0xDDu8; byte_len * 3]);
                    {
                        let ptr = frame_b.as_ptr();
                        let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
                        let mut st = None;
                        filter_and_compress_full_streaming(
                            bp,
                            1,
                            1,
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut oversized_shadow),
                            Some(&mut srv),
                            compressor,
                            |s| st = Some(s),
                        );
                        decode_stream(st.unwrap(), decompressor, &mut canvas, Some(&mut cli));
                    }
                    assert_shadow_exact(
                        oversized_shadow.pixels(),
                        &frame_b,
                        width,
                        height,
                        stride,
                        "warm_2pass",
                    );
                    assert!(
                        oversized_shadow.capacity() <= byte_len.saturating_mul(2),
                        "oversized shadow did not shrink"
                    );
                    assert_canvas_matches_frame(&canvas, &frame_b, meta, 0xCC);

                    // (c) `tile_cache = Some` cold-fill with early receiver drop
                    //     (`disconnected = true`).
                    let mut srv_drop = ServerTileCache::new();
                    let mut shadow_cold_drop = ShadowBuffer::new();
                    {
                        let ptr = frame_a.as_ptr();
                        let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
                        filter_and_compress_full_streaming(
                            bp,
                            1,
                            1,
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut shadow_cold_drop),
                            Some(&mut srv_drop),
                            compressor,
                            drop,
                        );
                    }
                    assert_shadow_exact(
                        shadow_cold_drop.pixels(),
                        &frame_a,
                        width,
                        height,
                        stride,
                        "cold_fill_drop",
                    );

                    // (d) `tile_cache = None` normal.
                    let mut shadow_nc = ShadowBuffer::new();
                    {
                        let ptr = frame_a.as_ptr();
                        let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
                        let mut st = None;
                        filter_and_compress_full_streaming(
                            bp,
                            1,
                            1,
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut shadow_nc),
                            None,
                            compressor,
                            |s| st = Some(s),
                        );
                        decode_stream(st.unwrap(), decompressor, &mut canvas, None);
                    }
                    assert_shadow_exact(
                        shadow_nc.pixels(),
                        &frame_a,
                        width,
                        height,
                        stride,
                        "nocache",
                    );
                    assert_canvas_matches_frame(&canvas, &frame_a, meta, 0xCC);

                    // (e) `tile_cache = None` early receiver drop (`disconnected = true`).
                    let mut shadow_nc_drop = ShadowBuffer::new();
                    {
                        let ptr = frame_b.as_ptr();
                        let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
                        filter_and_compress_full_streaming(
                            bp,
                            1,
                            1,
                            meta,
                            CompressionMode::Lossless,
                            Some(&mut shadow_nc_drop),
                            None,
                            compressor,
                            drop,
                        );
                    }
                    assert_shadow_exact(
                        shadow_nc_drop.pixels(),
                        &frame_b,
                        width,
                        height,
                        stride,
                        "nocache_drop",
                    );
                }
            }
        }

        // 2. `decompress_cache_puts_only` success (uninit slot commit + bit-exact
        //    subsequent `CacheHit` replay) and decode error (slot invalidated cleanly).
        let width = 300usize;
        let height = 270usize;
        let stride = width * 4;
        let byte_len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let frame = make_textured_document(width, height, stride, BufferFormat::Xrgb8888);
        let mut srv = ServerTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let mut wire_puts = Vec::new();
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                1,
                2,
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            st.unwrap().framed_write(&mut wire_puts).unwrap();
        }
        let mut wire_hits = Vec::new();
        {
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                1,
                2,
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            st.unwrap().framed_write(&mut wire_hits).unwrap();
        }

        let mut cli = ClientTileCache::new();
        {
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire_puts.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_cache_puts_only(validated, decompressor, &mut cli).unwrap();
        }
        assert_eq!(cli.occupied_slots(), srv.occupied_slots());
        assert_eq!(cli.used_bytes(), srv.used_bytes());

        let mut canvas = vec![0xCCu8; byte_len];
        {
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut wire_hits.as_slice(), |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let validated = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(validated, decompressor, &mut canvas, Some(&mut cli))
                .unwrap();
        }
        assert_canvas_matches_frame(&canvas, &frame, meta, 0xCC);

        // Validation error inside `decompress_cache_puts_only` (both on an
        // empty slot and attempting to overwrite an occupied slot) must
        // fail cleanly without mutating committed L2 slots.
        let r64 = TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        };
        let m64 = BufferMetadata {
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let occupied_before = cli.occupied_slots();
        let used_before = cli.used_bytes();
        let empty_slot = 900u32;
        let occupied_slot = 0u32;

        for target_slot in [empty_slot, occupied_slot] {
            let (tx, rx) = crossbeam_channel::unbounded();
            tx.send(Ok(CompressedTile {
                tile_idx: 0,
                cache_put: Some(CachePut::small(target_slot)),
                // Translucent Solid on Xrgb8888 triggers an immediate validation error.
                payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0x80])),
            }))
            .unwrap();
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: RawBufferHeader {
                    frame_seq: 0,
                    client: 1,
                    surface: 2,
                    metadata: m64,
                    incremental: true,
                    copy_rects: Vec::new(),
                    reset_tile_cache: None,
                    cache_seq: 0,
                    tile_rects: vec![r64],
                },
                tiles: rx,
            })
            .unwrap();
            assert!(decompress_cache_puts_only(validated, decompressor, &mut cli).is_err());
        }
        assert_eq!(cli.occupied_slots(), occupied_before);
        assert_eq!(cli.used_bytes(), used_before);
        assert!(cli.l2_slot_state(empty_slot).is_none());
        assert!(cli.l2_slot_state(occupied_slot).is_some());
    });
}

#[test]
fn test_miri_copy_and_scan_rect_to_shadow_uninit() {
    for (width, height) in [(1usize, 1usize), (17, 5), (33, 9)] {
        for pad_bytes in [0usize, 12usize] {
            let stride = width * 4 + pad_bytes;
            let byte_len = height * stride;
            let width_bytes = width * 4;
            let rect = TileRect {
                x: 0,
                y: 0,
                w: width as u32,
                h: height as u32,
            };

            // 1. Solid Xrgb with varying garbage byte 3.
            let mut src = vec![0x55u8; byte_len];
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    src[off] = 0x10;
                    src[off + 1] = 0x20;
                    src[off + 2] = 0x30;
                    src[off + 3] = ((y * 13 + x * 7) & 0xFF) as u8;
                }
            }
            let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
            let p = src.as_ptr();
            // SAFETY: `src` stays live and immutable for this call.
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let meta = {
                let sr = DisjointImageMut::from_uninit_slice(
                    &mut shadow.spare_capacity_mut()[..byte_len],
                    stride,
                );
                // SAFETY: `sr` covers `byte_len` exclusively owned uninitialized bytes.
                unsafe {
                    let m = copy_and_scan_rect_to_shadow_with::<ScalarKernel, false>(
                        ScalarKernel,
                        bp,
                        sr,
                        stride,
                        rect,
                    );
                    zero_shadow_row_padding(sr, width_bytes, rect);
                    m
                }
            };
            // SAFETY: Every pixel and padding byte in `0..byte_len` was initialized above.
            unsafe { shadow.set_len(byte_len) };
            assert_eq!(
                meta,
                RectScanMeta {
                    solid_px: Some([0x10, 0x20, 0x30, 0xFF]),
                    all_opaque: true,
                }
            );
            for y in 0..height {
                let row = y * stride;
                assert_eq!(
                    &shadow[row..row + width_bytes],
                    &src[row..row + width_bytes]
                );
            }

            // 2. Non-solid Argb opaque, then single pixel alpha = 0xFE at end.
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    src[off] = (x & 0xFF) as u8;
                    src[off + 1] = (y & 0xFF) as u8;
                    src[off + 2] = 0x77;
                    src[off + 3] = 0xFF;
                }
            }
            let mut shadow2: Vec<u8> = Vec::with_capacity(byte_len);
            let p2 = src.as_ptr();
            // SAFETY: `src` stays live and immutable for this call.
            let bp2 = unsafe { BufferPointer::new(&p2, byte_len) };
            let meta2 = {
                let sr2 = DisjointImageMut::from_uninit_slice(
                    &mut shadow2.spare_capacity_mut()[..byte_len],
                    stride,
                );
                // SAFETY: `sr2` covers `byte_len` exclusively owned uninitialized bytes.
                unsafe {
                    let m = copy_and_scan_rect_to_shadow_with::<ScalarKernel, true>(
                        ScalarKernel,
                        bp2,
                        sr2,
                        stride,
                        rect,
                    );
                    zero_shadow_row_padding(sr2, width_bytes, rect);
                    m
                }
            };
            // SAFETY: Every pixel and padding byte in `0..byte_len` was initialized above.
            unsafe { shadow2.set_len(byte_len) };
            assert!(meta2.all_opaque);
            assert_eq!(meta2.solid_px.is_some(), width == 1 && height == 1);

            src[(height - 1) * stride + (width - 1) * 4 + 3] = 0xFE;
            let mut shadow3: Vec<u8> = Vec::with_capacity(byte_len);
            let p3 = src.as_ptr();
            // SAFETY: `src` stays live and immutable for this call.
            let bp3 = unsafe { BufferPointer::new(&p3, byte_len) };
            let meta3 = {
                let sr3 = DisjointImageMut::from_uninit_slice(
                    &mut shadow3.spare_capacity_mut()[..byte_len],
                    stride,
                );
                // SAFETY: `sr3` covers `byte_len` exclusively owned uninitialized bytes.
                unsafe {
                    let m = copy_and_scan_rect_to_shadow_with::<ScalarKernel, true>(
                        ScalarKernel,
                        bp3,
                        sr3,
                        stride,
                        rect,
                    );
                    zero_shadow_row_padding(sr3, width_bytes, rect);
                    m
                }
            };
            // SAFETY: Every pixel and padding byte in `0..byte_len` was initialized above.
            unsafe { shadow3.set_len(byte_len) };
            assert!(!meta3.all_opaque);
            assert_eq!(meta3.solid_px.is_some(), width == 1 && height == 1);

            // 3. Matching 3-point pre-probe pixels `(0,0)`, `(w/2,h/2)`, `(w-1,h-1)`
            //    with a differing 4th non-probe pixel must still report non-solid / non-opaque.
            if width > 1 && height > 1 {
                for y in 0..height {
                    for x in 0..width {
                        let off = y * stride + x * 4;
                        src[off..off + 4].copy_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
                    }
                }
                // Perturb top-right `(width - 1, 0)` (not one of the 3 probe points).
                let fourth_off = (width - 1) * 4;
                src[fourth_off] ^= 0x01;
                let mut shadow4: Vec<u8> = Vec::with_capacity(byte_len);
                let sr4 = DisjointImageMut::from_uninit_slice(
                    &mut shadow4.spare_capacity_mut()[..byte_len],
                    stride,
                );
                let p4 = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this call.
                let bp4 = unsafe { BufferPointer::new(&p4, byte_len) };
                // SAFETY: `sr4` covers `byte_len` exclusively owned uninitialized bytes.
                let meta4_xrgb = unsafe {
                    copy_and_scan_rect_to_shadow_with::<ScalarKernel, false>(
                        ScalarKernel,
                        bp4,
                        sr4,
                        stride,
                        rect,
                    )
                };
                assert_eq!(
                    meta4_xrgb,
                    RectScanMeta {
                        solid_px: None,
                        all_opaque: true,
                    }
                );
                src[fourth_off] ^= 0x01;
                src[fourth_off + 3] = 0xFE;
                let p5 = src.as_ptr();
                // SAFETY: `src` stays live and immutable for this call.
                let bp5 = unsafe { BufferPointer::new(&p5, byte_len) };
                // SAFETY: `sr4` covers `byte_len` exclusively owned uninitialized bytes.
                let meta4_argb = unsafe {
                    copy_and_scan_rect_to_shadow_with::<ScalarKernel, true>(
                        ScalarKernel,
                        bp5,
                        sr4,
                        stride,
                        rect,
                    )
                };
                assert_eq!(
                    meta4_argb,
                    RectScanMeta {
                        solid_px: None,
                        all_opaque: false,
                    }
                );
            }
        }
    }
}

/// Fast Miri-safe parity test for [`RowDiffKernel::screen_and_diff_row_band_2d`],
/// directly exercising the `x86` `aes` and `vaes` row-band screening and
/// bailout paths (without Zstd FFI) across `Xrgb8888` and `Argb8888`.
#[test]
fn test_screen_and_diff_row_band_2d_miri_safe() {
    #[cfg(all(target_arch = "x86_64", target_feature = "aes"))]
    assert!(tile_hash::has_hw_aes());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
        target_feature = "aes",
    ))]
    assert!(tile_hash::has_hw_vaes());

    // 3 full 128-px quadrants (hitting the inline 512 B/row AES/VAES screening
    // loop) + 1 clipped 13-px right-edge quadrant (hitting `hash_rect_only_raw`),
    // with non-zero `y0 = 1`, `ch = 4`, and padded row stride.
    let width = 3 * SUBTILE_W + 13;
    let y0 = 1usize;
    let ch = 4usize;
    let y1 = y0 + ch;
    let total_h = y1 + 1;
    let stride_px = width + 3;
    let stride = stride_px * 4;
    let len = total_h * stride;
    let n_qx = width.div_ceil(SUBTILE_W);
    assert_eq!(n_qx, 4);

    let key = tile_hash::TileHashKey::from_seed(0x5C7E_E412_3456_789A);
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    let run_screen = |tier: Option<arch::Tier>,
                      has_alpha: bool,
                      src: &[u8],
                      shadow: &mut [u8],
                      prev_hashes: &mut [tile_hash::TileHash]|
     -> (bool, Vec<SlotDirty>, Vec<tile_hash::TileHashResult>) {
        let slots: Vec<AtomicU32> = (0..n_qx)
            .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
            .collect();
        let mut scans = SlotScans::new(n_qx, key);
        let src_ptr = src.as_ptr();
        // SAFETY: `src` stays live and immutable for the duration of this scope.
        let bp = unsafe { BufferPointer::new(&src_ptr, len) };
        // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
        let aos = unsafe { bp.cast::<Vec4u8>() };
        let src_img = ImagePointer::new(aos, width, total_h, stride_px);
        let shadow_rows = DisjointImageMut::from_slice(shadow, stride);
        let ctx = ActiveRowBandCtx {
            data: bp,
            src: src_img,
            shadow: shadow_rows,
            stride,
            y0,
            y1,
            slot_base: 0,
            dirty_slots: &slots,
            slot_scans: Some(&scans),
            cache_non_empty: true,
        };
        // SAFETY: Single-threaded test owns all rows `[y0, y1)` of `shadow`,
        // `ctx.slot_scans` matches `&scans`, and `prev_hashes.len() == n_qx`.
        let valid = unsafe {
            match (tier, has_alpha) {
                (None, false) => {
                    ScalarKernel.screen_and_diff_row_band_2d::<false>(&ctx, &scans, prev_hashes)
                },
                (None, true) => {
                    ScalarKernel.screen_and_diff_row_band_2d::<true>(&ctx, &scans, prev_hashes)
                },
                (Some(t), false) => t.dispatch_unsafe(TestScreenRowBand2d::<false> {
                    ctx,
                    scans: &scans,
                    prev_hashes,
                }),
                (Some(t), true) => t.dispatch_unsafe(TestScreenRowBand2d::<true> {
                    ctx,
                    scans: &scans,
                    prev_hashes,
                }),
            }
        };
        let decoded = slots
            .iter()
            .map(|s| SlotDirty::decode(s.load(Ordering::Relaxed)))
            .collect();
        (valid, decoded, scans.as_slice().to_vec())
    };

    for has_alpha in [false, true] {
        let mut base = vec![0xA5u8; len];
        for y in 0..total_h {
            for x in 0..width {
                let off = y * stride + x * 4;
                base[off] = ((x * 13 + y * 7 + 11) & 0xFF) as u8;
                base[off + 1] = ((x * 5 + y * 17 + 23) & 0xFF) as u8;
                base[off + 2] = ((x * 19 + y * 3 + 37) & 0xFF) as u8;
                base[off + 3] = if has_alpha {
                    0x80u8.wrapping_add(((x + y * 5) & 0x7F) as u8)
                } else {
                    ((x * 29 + y) & 0xFF) as u8
                };
            }
        }
        let mut init_hashes = vec![[0u8; 16]; n_qx];
        for (qx, slot_hash) in init_hashes.iter_mut().enumerate() {
            let x0 = qx * SUBTILE_W;
            let cw = (width - x0).min(SUBTILE_W);
            let qrect = TileRect {
                x: x0 as u32,
                y: y0 as u32,
                w: cw as u32,
                h: ch as u32,
            };
            // SAFETY: `qrect` lies strictly within `base`.
            *slot_hash = unsafe {
                if has_alpha {
                    tile_hash::hash_rect_from_shadow::<true>(&key, base.as_ptr(), stride, qrect)
                        .hash
                } else {
                    tile_hash::hash_rect_from_shadow::<false>(&key, base.as_ptr(), stride, qrect)
                        .hash
                }
            };
        }

        // Case 1: Mixed unchanged + solid opaque + clipped translucent (no bailout),
        // followed by a clean re-screen using the updated `prev_hashes`.
        let mut src_mixed = base.clone();
        if !has_alpha {
            // X-byte perturbation in Q0 must be ignored on `Xrgb8888`.
            for y in y0..y1 {
                src_mixed[y * stride + 9 * 4 + 3] ^= 0x55;
            }
        }
        for y in y0..y1 {
            for x in SUBTILE_W..(2 * SUBTILE_W) {
                let off = y * stride + x * 4;
                src_mixed[off..off + 4].copy_from_slice(&[0x22, 0x44, 0x66, 0xFF]);
            }
            for x in (3 * SUBTILE_W)..width {
                let off = y * stride + x * 4;
                src_mixed[off..off + 4].copy_from_slice(&[0x10, 0x20, 0x30, 0x80]);
            }
        }

        let mut sh_ref = base.clone();
        let mut h_ref = init_hashes.clone();
        let (v_ref, d_ref, sc_ref) =
            run_screen(None, has_alpha, &src_mixed, &mut sh_ref, &mut h_ref);
        assert!(v_ref);
        assert_eq!(d_ref[0], SlotDirty::Clean);
        assert_eq!(d_ref[1], SlotDirty::Full);
        assert_eq!(d_ref[2], SlotDirty::Clean);
        assert_eq!(d_ref[3], SlotDirty::Full);
        assert_eq!(
            sc_ref[1].meta,
            RectScanMeta {
                solid_px: Some([0x22, 0x44, 0x66, 0xFF]),
                all_opaque: true,
            }
        );
        assert_eq!(
            sc_ref[3].meta,
            RectScanMeta {
                solid_px: Some([0x10, 0x20, 0x30, if has_alpha { 0x80 } else { 0xFF }]),
                all_opaque: !has_alpha,
            }
        );

        for &tier in &tiers {
            let mut sh_k = base.clone();
            let mut h_k = init_hashes.clone();
            let (v_k, d_k, sc_k) =
                run_screen(Some(tier), has_alpha, &src_mixed, &mut sh_k, &mut h_k);
            assert_eq!(
                v_k, v_ref,
                "mixed valid mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                d_k, d_ref,
                "mixed dirty mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                h_k, h_ref,
                "mixed hashes mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                sc_k, sc_ref,
                "mixed scans mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                sh_k, sh_ref,
                "mixed shadow mismatch tier={tier:?} alpha={has_alpha}"
            );

            // Follow-up screen pass on identical frame must observe all Clean.
            let sh_before = sh_k.clone();
            let (v2, d2, _) = run_screen(Some(tier), has_alpha, &src_mixed, &mut sh_k, &mut h_k);
            assert!(v2);
            assert!(d2.iter().all(|&d| d == SlotDirty::Clean));
            assert_eq!(sh_k, sh_before);
        }

        // Case 2: 3 dirty quadrants (`> SCREEN_MAX_MISMATCHES`) with Q3 remaining
        // -> triggers `finish_screen_bailout_impl` (`shifted_shadow` + `sync_band_quad_hashes`).
        let mut src_bail = base.clone();
        // Q0: small 1-pixel crop.
        src_bail[y0 * stride + 5 * 4] ^= 0x33;
        // Q1: solid opaque full quadrant.
        for y in y0..y1 {
            for x in SUBTILE_W..(2 * SUBTILE_W) {
                let off = y * stride + x * 4;
                src_bail[off..off + 4].copy_from_slice(&[0x31, 0x52, 0x73, 0xFF]);
            }
        }
        // Q2: single-pixel diff (alpha-only on Argb, RGB on Xrgb) -> triggers bailout after Q2.
        let q2_off = (y0 + 1) * stride + (2 * SUBTILE_W + 7) * 4;
        if has_alpha {
            src_bail[q2_off + 3] ^= 0x40;
        } else {
            src_bail[q2_off + 1] ^= 0x40;
        }
        // Q3: solid translucent edit handled by bailout's `diff_and_update_row_band_2d_impl`.
        for y in y0..y1 {
            for x in (3 * SUBTILE_W)..width {
                let off = y * stride + x * 4;
                src_bail[off..off + 4].copy_from_slice(&[0x11, 0x88, 0xCC, 0x40]);
            }
        }

        let mut sh_bref = base.clone();
        let mut h_bref = init_hashes.clone();
        let (vb_ref, db_ref, scb_ref) =
            run_screen(None, has_alpha, &src_bail, &mut sh_bref, &mut h_bref);
        assert!(vb_ref);
        assert_eq!(db_ref[1], SlotDirty::Full);
        assert_eq!(db_ref[3], SlotDirty::Full);

        for &tier in &tiers {
            let mut sh_bk = base.clone();
            let mut h_bk = init_hashes.clone();
            let (vb_k, db_k, scb_k) =
                run_screen(Some(tier), has_alpha, &src_bail, &mut sh_bk, &mut h_bk);
            assert_eq!(
                vb_k, vb_ref,
                "bailout valid mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                db_k, db_ref,
                "bailout dirty mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                h_bk, h_bref,
                "bailout hashes mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                scb_k, scb_ref,
                "bailout scans mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                sh_bk, sh_bref,
                "bailout shadow mismatch tier={tier:?} alpha={has_alpha}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_half_dram_hash_screening_correctness_and_invalidation() {
    let mut comp = ShardingCompressor::new(
        NonZeroUsize::new(if cfg!(miri) { 1 } else { 4 }).unwrap(),
        1,
    )
    .unwrap();
    let mut decomp =
        ShardingDecompressor::new(NonZeroUsize::new(if cfg!(miri) { 1 } else { 2 }).unwrap())
            .unwrap();

    // Non-128-multiple width & height (`5 * 128 + 29 = 669`, `2 * 128 + 20 = 276`)
    // with non-tight row stride (`+ 16` bytes padding) to cover interior, right-edge,
    // and bottom-edge quadrants across both `Xrgb8888` and `Argb8888`.
    let w = if cfg!(miri) {
        3 * SUBTILE_W + 13
    } else {
        5 * SUBTILE_W + 29
    };
    let h = if cfg!(miri) {
        SUBTILE_H + 16
    } else {
        2 * SUBTILE_H + 20
    };
    let stride = (w + 4) * 4;
    let len = h * stride;
    let n_qy = h.div_ceil(SUBTILE_H);

    let make_frame = |seed: u8, has_alpha: bool| -> Vec<u8> {
        let mut out = vec![0u8; len];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                out[off] = seed.wrapping_add(((x * 13 + y * 7) & 0xFF) as u8);
                out[off + 1] = seed.wrapping_add(((x * 5 + y * 11) & 0xFF) as u8);
                out[off + 2] = seed.wrapping_add(((x * 17 + y * 3) & 0xFF) as u8);
                out[off + 3] = if has_alpha {
                    0x80u8.wrapping_add(((x + y * 3) & 0x7F) as u8)
                } else {
                    ((x * 19 + y) & 0xFF) as u8
                };
            }
        }
        out
    };

    let run_pair_and_assert_exact =
        |tier: arch::Tier,
         meta: BufferMetadata,
         frames: &[(&[u8], Option<&[RowBand]>)],
         comp: &mut ShardingCompressor,
         decomp: &mut ShardingDecompressor| {
            let mut sh_screen = ShadowBuffer::new();
            let mut sh_plain = ShadowBuffer::new();
            let mut srv_screen = ServerTileCache::new();
            let mut srv_plain = ServerTileCache::new();
            let mut cli_screen = ClientTileCache::new();
            let mut cli_plain = ClientTileCache::new();
            let mut out_screen = vec![0u8; len];
            let mut out_plain = vec![0u8; len];

            // Frame 0: full sync seeds `quad_hashes`.
            let (f0, _) = frames[0];
            let p0 = f0.as_ptr();
            let bp0 = unsafe { BufferPointer::new(&p0, len) };
            let mut s_scr = None;
            let mut s_pln = None;
            filter_and_compress_full_streaming_with_tier(
                tier,
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut sh_screen),
                Some(&mut srv_screen),
                comp,
                |s| s_scr = Some(s),
            );
            filter_and_compress_full_streaming_with_tier(
                tier,
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut sh_plain),
                Some(&mut srv_plain),
                comp,
                |s| s_pln = Some(s),
            );
            assert_eq!(sh_screen.valid_band_count(), n_qy);
            let mut w_scr = Vec::new();
            let mut w_pln = Vec::new();
            s_scr.unwrap().framed_write(&mut w_scr).unwrap();
            s_pln.unwrap().framed_write(&mut w_pln).unwrap();
            let decode = |wire: &[u8],
                          out: &mut [u8],
                          cli: &mut ClientTileCache,
                          decomp: &mut ShardingDecompressor| {
                if wire.is_empty() {
                    return;
                }
                let mut rx = None;
                let mut cursor = wire;
                CompressedTileStream::read_from_stream(&mut cursor, |s| {
                    rx = Some(s);
                    Ok(())
                })
                .unwrap();
                let val = ValidatedTileStream::new(rx.unwrap()).unwrap();
                if !val.copy_rects().is_empty() {
                    apply_copy_rects_in_place(out, stride, val.copy_rects());
                }
                decompress_and_unfilter_streaming(val, decomp, out, Some(cli)).unwrap();
            };
            decode(&w_scr, &mut out_screen, &mut cli_screen, decomp);
            decode(&w_pln, &mut out_plain, &mut cli_plain, decomp);
            assert_eq!(out_screen, out_plain);

            for (step, &(frame, bands)) in frames[1..].iter().enumerate() {
                let p = frame.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st_scr = None;
                let mut st_pln = None;
                let res_scr = filter_and_compress_incremental_streaming_impl(
                    tier,
                    bp,
                    1,
                    1,
                    meta,
                    CompressionMode::Lossless,
                    bands,
                    &mut sh_screen,
                    Some(&mut srv_screen),
                    comp,
                    FrameHints::default(),
                    true,
                    |s| st_scr = Some(s),
                );
                let res_pln = filter_and_compress_incremental_streaming_impl(
                    tier,
                    bp,
                    1,
                    1,
                    meta,
                    CompressionMode::Lossless,
                    bands,
                    &mut sh_plain,
                    Some(&mut srv_plain),
                    comp,
                    FrameHints::default(),
                    false,
                    |s| st_pln = Some(s),
                );
                assert_eq!(
                    res_scr, res_pln,
                    "step {step}: IncrementalFrameResult mismatch"
                );
                let mut wb_scr = Vec::new();
                let mut wb_pln = Vec::new();
                if let Some(s) = st_scr {
                    s.framed_write(&mut wb_scr).unwrap();
                }
                if let Some(s) = st_pln {
                    s.framed_write(&mut wb_pln).unwrap();
                }
                assert_eq!(wb_scr.len(), wb_pln.len(), "step {step}: wire len mismatch");
                decode(&wb_scr, &mut out_screen, &mut cli_screen, decomp);
                decode(&wb_pln, &mut out_plain, &mut cli_plain, decomp);
                assert_eq!(out_screen, out_plain, "step {step}: decoded pixel mismatch");
                assert_eq!(
                    srv_screen.occupied_slots(),
                    srv_plain.occupied_slots(),
                    "step {step}: cache slot count mismatch"
                );
            }
            sh_screen
        };

    let tiers = arch::Tier::supported_tiers();
    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let f0 = make_frame(1, has_alpha);
        // Step 1: exact same pixels (plus X-byte perturbation on Xrgb8888 -> MUST stay Clean!).
        let mut f1 = f0.clone();
        if !has_alpha {
            for y in 0..h {
                f1[y * stride + 5 * 4 + 3] ^= 0x77;
            }
        }
        // Step 2: 1 small cropped edit (< 1024 px) in Q0 + 1 alpha-only edit in right edge.
        let mut f2 = f1.clone();
        for y in 10..20 {
            for x in 10..20 {
                f2[y * stride + x * 4] ^= 0x55;
            }
        }
        f2[(15 * stride) + (w - 3) * 4 + 3] ^= 0x40;
        // Step 3: identical to Step 2 (verifies prev_quad_hashes updated on small crop & edge!).
        let f3 = f2.clone();
        // Step 4: trigger mid-band bailout (`> SCREEN_MAX_MISMATCHES` dirty quads in band 0,
        // mixing small crop, large crop >= 1024 px, and `bbox.full` + right edge).
        let mut f4 = f3.clone();
        for y in 0..16 {
            for x in 0..8 {
                f4[y * stride + x * 4 + 1] ^= 0x33;
            }
        }
        for y in 4..44 {
            for x in SUBTILE_W..(SUBTILE_W + 40) {
                f4[y * stride + x * 4 + 2] ^= 0x44;
            }
        }
        for y in 0..SUBTILE_H {
            for x in (2 * SUBTILE_W)..(3 * SUBTILE_W) {
                f4[y * stride + x * 4] ^= 0x66;
            }
        }
        for y in 0..SUBTILE_H {
            for x in (3 * SUBTILE_W)..w {
                f4[y * stride + x * 4 + 1] ^= 0x22;
            }
        }
        // Step 5: full-frame redraw (triggers Tier-0 dense_dirty_bands skip + free re-seed).
        let f5 = make_frame(99, has_alpha);
        // Step 6: identical to Step 5 (must be Clean with valid bands).
        let f6 = f5.clone();
        // Step 7: unaligned partial band (`y = 4..8` Strip1D + `y = 10..40` unaligned RowBand2D).
        let mut f7 = f6.clone();
        for y in 4..40 {
            for x in 0..32 {
                f7[y * stride + x * 4] ^= 0x19;
            }
        }
        let partial_bands = [RowBand { y0: 4, y1: 8 }, RowBand { y0: 10, y1: 40 }];
        // Step 8: follow-up full-frame incremental commit after unaligned partial invalidation.
        let f8 = f7.clone();

        let seq: [(&[u8], Option<&[RowBand]>); 9] = [
            (&f0, None),
            (&f1, None),
            (&f2, None),
            (&f3, None),
            (&f4, None),
            (&f5, None),
            (&f6, None),
            (&f7, Some(&partial_bands)),
            (&f8, None),
        ];
        for &tier in &tiers {
            let mut sh = run_pair_and_assert_exact(tier, meta, &seq, &mut comp, &mut decomp);
            // Band 0 was invalidated by unaligned `partial_bands`, while untouched bands stay valid.
            assert_eq!(sh.valid_band_count(), n_qy - 1);
            // Mutating via `pixels_mut()` invalidates all cached bands.
            sh.pixels_mut()[0] ^= 1;
            assert_eq!(sh.valid_band_count(), 0);
        }
    }

    // Verify key-change invalidation & early-disconnect invalidation.
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let f0 = make_frame(7, false);
    let p0 = f0.as_ptr();
    let bp0 = unsafe { BufferPointer::new(&p0, len) };
    let mut sh = ShadowBuffer::new();
    let mut srv1 = ServerTileCache::new();
    filter_and_compress_full_streaming(
        bp0,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        Some(&mut sh),
        Some(&mut srv1),
        &mut comp,
        drop,
    );
    assert_eq!(
        sh.valid_band_count(),
        0,
        "early disconnect cold-fill must invalidate quad hashes"
    );

    let mut srv2 = ServerTileCache::new();
    let mut st = None;
    filter_and_compress_full_streaming(
        bp0,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        Some(&mut sh),
        Some(&mut srv2),
        &mut comp,
        |s| st = Some(s),
    );
    drop(st);
    assert_eq!(sh.valid_band_count(), n_qy);

    // Swapping to a different `ServerTileCache` (different random `TileHashKey`)
    // must cleanly invalidate and still detect a 1-pixel edit.
    let mut srv3 = ServerTileCache::new();
    let mut f_edit = f0;
    f_edit[4] ^= 0xFF;
    let pe = f_edit.as_ptr();
    let bpe = unsafe { BufferPointer::new(&pe, len) };
    let mut st_edit = None;
    let res = filter_and_compress_incremental_streaming(
        bpe,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        None,
        &mut sh,
        Some(&mut srv3),
        &mut comp,
        |s| st_edit = Some(s),
    );
    assert_eq!(res.dirty_tiles.len(), 1);
    assert_eq!(sh.valid_band_count(), 0);
    assert_eq!(sh.pixels(), f_edit.as_slice());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_zero_shadow_read_full_band_overwrite() {
    let mut comp_1t = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp_mt = ShardingCompressor::new(
        NonZeroUsize::new(if cfg!(miri) { 1 } else { 4 }).unwrap(),
        1,
    )
    .unwrap();
    let mut decomp =
        ShardingDecompressor::new(NonZeroUsize::new(if cfg!(miri) { 1 } else { 2 }).unwrap())
            .unwrap();

    // Non-multiple-of-128 width (`n_strips >= 4`) and height covering 2
    // full 128-row bands plus a trailing short bottom band (`ch = 36 >= 32`)
    // that exercises Tier-0 trailing-band candidate propagation.
    let w = if cfg!(miri) { 900usize } else { 1313usize };
    let h = 2 * SUBTILE_H + 36;
    let stride = w * 4;
    let len = h * stride;
    let n_qy = h.div_ceil(SUBTILE_H);
    assert!(scroll::strip_count(w) >= 4);

    let make_frame = |seed: u32, has_alpha: bool| -> Vec<u8> {
        let mut buf = vec![0u8; len];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                let v = (x as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add((y as u32).wrapping_mul(2246822519))
                    .wrapping_add(seed.wrapping_mul(3266489917));
                buf[off] = (v & 0xFF) as u8;
                buf[off + 1] = ((v >> 8) & 0xFF) as u8;
                buf[off + 2] = ((v >> 16) & 0xFF) as u8;
                buf[off + 3] = if has_alpha {
                    if (x + y) % 13 == 0 { 0x80 } else { 0xFF }
                } else {
                    ((v >> 24) & 0xFF) as u8
                };
            }
        }
        buf
    };

    let decode_frame =
        |wire: &[u8], out: &mut [u8], cli: &mut ClientTileCache, dec: &mut ShardingDecompressor| {
            if wire.is_empty() {
                return;
            }
            let mut rx = None;
            let mut cursor = wire;
            CompressedTileStream::read_from_stream(&mut cursor, |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let val = ValidatedTileStream::new(rx.unwrap()).unwrap();
            if !val.copy_rects().is_empty() {
                apply_copy_rects_in_place(out, stride, val.copy_rects());
            }
            decompress_and_unfilter_streaming(val, dec, out, Some(cli)).unwrap();
        };

    let assert_pixels_equal = |got: &[u8], want: &[u8], has_alpha: bool, label: &str| {
        if has_alpha {
            assert_eq!(got, want, "{label}: Argb pixel mismatch");
        } else {
            for (i, (g, e)) in got
                .as_chunks::<4>()
                .0
                .iter()
                .zip(want.as_chunks::<4>().0.iter())
                .enumerate()
            {
                assert_eq!(g[..3], e[..3], "{label}: Xrgb RGB mismatch at px {i}");
            }
        }
    };

    let tier = arch::Tier::detect();
    let formats: &[BufferFormat] = if cfg!(miri) {
        &[BufferFormat::Argb8888]
    } else {
        &[BufferFormat::Xrgb8888, BufferFormat::Argb8888]
    };

    for &format in formats {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };

        let f0 = make_frame(1, has_alpha);

        // Step 1: full-band overwrite across `x >= SUBTILE_W` (>= 80% of
        // strips changed) while keeping sidebar column `qx = 0` identical
        // (with garbage byte-3 perturbation on `Xrgb8888`).
        let mut f1 = make_frame(2, has_alpha);
        for y in 0..h {
            let row = y * stride;
            f1[row..row + SUBTILE_W * 4].copy_from_slice(&f0[row..row + SUBTILE_W * 4]);
            if !has_alpha {
                for x in 0..SUBTILE_W {
                    f1[row + x * 4 + 3] ^= 0x5A;
                }
            }
        }

        // Step 2: thin 32px banner over band 0's Tier-0 probe row (`y = 32..64`).
        let mut f2 = f1.clone();
        for y in 32..64 {
            for x in 0..w {
                let off = y * stride + x * 4;
                f2[off] ^= 0x3C;
            }
        }

        // Step 3: 64px full-width banner straddling band 0/1 (`y = 96..160`).
        let mut f3 = f2.clone();
        for y in 96..160 {
            for x in 0..w {
                let off = y * stride + x * 4;
                f3[off + 1] ^= 0x69;
            }
        }

        // Step 4: 96px full-width banner straddling band 0/1 (`y = 80..176`,
        // 48px in band 0 + 48px in band 1 -> still below 45% crop cap).
        let mut f4 = f3.clone();
        for y in 80..176 {
            for x in 0..w {
                let off = y * stride + x * 4;
                f4[off + 2] ^= 0xA5;
            }
        }

        // Step 5: 100%-replaced full redraw after invalidating `band_valid`
        // (exercises `!was_valid` 100%-strip overwrite + `band_valid` recovery).
        let f5 = make_frame(5, has_alpha);

        // Step 6: identical to Step 5 (must emit 0 dirty tiles with valid bands).
        let f6 = f5.clone();

        // Step 7: horizontal scroll (`dx = 64, dy = 0`) producing non-empty
        // `copy_rects` on the non-vertical path, which must suppress
        // `full_cand_bands` so scrolled interior stays clean.
        let mut f7 = make_frame(7, has_alpha);
        for y in 0..h {
            let row = y * stride;
            f7[row + 64 * 4..row + w * 4].copy_from_slice(&f6[row..row + (w - 64) * 4]);
        }

        let mut run_seq = |enable_screening: bool, comp: &mut ShardingCompressor| {
            let mut sh = ShadowBuffer::new();
            let mut srv = ServerTileCache::new();
            let mut cli = ClientTileCache::new();
            let mut out = vec![0u8; len];

            // Cold-fill `f0`.
            let p0 = f0.as_ptr();
            // SAFETY: `p0` points to `f0.len() == len` live bytes.
            let bp0 = unsafe { BufferPointer::new(&p0, len) };
            let mut st0 = None;
            filter_and_compress_full_streaming(
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut sh),
                Some(&mut srv),
                comp,
                |s| st0 = Some(s),
            );
            let mut w0 = Vec::new();
            st0.unwrap().framed_write(&mut w0).unwrap();
            decode_frame(&w0, &mut out, &mut cli, &mut decomp);
            assert_pixels_equal(&out, &f0, has_alpha, "step 0 cold-fill");
            assert_eq!(sh.valid_band_count(), n_qy);

            let steps: [(&[u8], bool, &str); 7] = [
                (&f1, false, "step 1 sidebar full overwrite"),
                (&f2, false, "step 2 32px banner"),
                (&f3, false, "step 3 64px straddling banner"),
                (&f4, false, "step 4 96px straddling banner"),
                (&f5, true, "step 5 !was_valid full redraw"),
                (&f6, false, "step 6 clean post-recovery"),
                (&f7, false, "step 7 horizontal scroll copy_rect"),
            ];
            let mut results = Vec::new();
            for (frame, invalidate_before, label) in steps {
                if invalidate_before {
                    sh.quad_hashes.invalidate_y_range(0, h);
                    assert_eq!(sh.valid_band_count(), 0);
                }
                let p = frame.as_ptr();
                // SAFETY: `p` points to `frame.len() == len` live bytes.
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st = None;
                let res = filter_and_compress_incremental_streaming_impl(
                    tier,
                    bp,
                    1,
                    1,
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh,
                    Some(&mut srv),
                    comp,
                    FrameHints::default(),
                    enable_screening,
                    |s| st = Some(s),
                );
                let mut wire = Vec::new();
                if let Some(s) = st {
                    s.framed_write(&mut wire).unwrap();
                }
                decode_frame(&wire, &mut out, &mut cli, &mut decomp);
                assert_pixels_equal(&out, frame, has_alpha, label);
                if has_alpha {
                    assert_eq!(sh.pixels(), frame, "{label}: shadow mismatch");
                }
                results.push((res, wire.len(), sh.valid_band_count(), out.clone()));
            }
            results
        };

        let plain_mt = run_seq(false, &mut comp_mt);
        let scr_mt = run_seq(true, &mut comp_mt);

        // Step 1: unchanged sidebar column `x < SUBTILE_W` stayed Clean,
        // and all bands preserved `band_valid == true`.
        assert!(
            scr_mt[0]
                .0
                .dirty_tiles
                .iter()
                .all(|r| r.x >= SUBTILE_W as u32),
            "{format:?}: unchanged sidebar column was marked dirty: {:?}",
            scr_mt[0].0.dirty_tiles
        );
        assert_eq!(scr_mt[0].2, n_qy, "{format:?}: band_valid lost on step 1");

        // Steps 2-4: thin banners must stay tightly cropped to their exact
        // vertical extent (`32`, `64`, `96` px, never escalated to `128`/`256`
        // full tiles) and match baseline wire length exactly.
        for (idx, max_h) in [(1usize, 32u32), (2, 64), (3, 96)] {
            assert!(
                !scr_mt[idx].0.dirty_tiles.is_empty()
                    && scr_mt[idx].0.dirty_tiles.iter().all(|r| r.h <= max_h),
                "{format:?}: banner step {} lost tight crop: {:?}",
                idx + 1,
                scr_mt[idx].0.dirty_tiles
            );
            assert_eq!(
                scr_mt[idx].0,
                plain_mt[idx].0,
                "{format:?}: banner step {} rects diverged from baseline",
                idx + 1
            );
            assert_eq!(
                scr_mt[idx].1,
                plain_mt[idx].1,
                "{format:?}: banner step {} wire bytes diverged from baseline",
                idx + 1
            );
        }

        // Step 5: `!was_valid` 100%-strip redraw recovered `band_valid == n_qy`.
        assert_eq!(
            scr_mt[4].2, n_qy,
            "{format:?}: !was_valid full redraw did not recover all bands"
        );
        // Step 6: clean follow-up emitted 0 dirty tiles with valid bands.
        assert!(scr_mt[5].0.dirty_tiles.is_empty());
        assert_eq!(scr_mt[5].2, n_qy);

        // Step 7: horizontal scroll emitted a non-empty CopyRect and did
        // NOT falsely full-overwrite scrolled interior columns.
        assert!(
            !scr_mt[6].0.copy_rects.is_empty(),
            "{format:?}: expected horizontal CopyRect on step 7"
        );
        assert_eq!(
            scr_mt[6].0, plain_mt[6].0,
            "{format:?}: horizontal scroll dirty_tiles diverged from baseline"
        );

        // Every step must match `enable_screening = false` decoded pixels.
        for (i, (s, p)) in scr_mt.iter().zip(plain_mt.iter()).enumerate() {
            assert_eq!(
                s.3,
                p.3,
                "{format:?}: step {} decoded pixels diverged from baseline",
                i + 1
            );
        }

        // 1T vs MT bit-exact parity (outside Miri where comp_mt is 1T).
        if !cfg!(miri) {
            let scr_1t = run_seq(true, &mut comp_1t);
            assert_eq!(scr_mt, scr_1t, "{format:?}: 1T vs MT parity mismatch");
        }
    }
}

#[test]
fn test_dormant_shadow_parallel_chunks_miri_sound() {
    // Pure-Rust codec exercising the exact parallel disjoint-slot compress
    // and uninitialized `Vec<u8>` decompress paths under both native and
    // `--cfg miri` builds.
    let mut pool = WorkerPool::new(
        NonZeroUsize::new(if cfg!(miri) { 2 } else { 4 }).unwrap(),
        || Ok(()),
    )
    .unwrap();

    for &(len, chunk_size) in &[(4096usize, 1024usize), (4321, 1024), (512, 1024)] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
            .collect();

        // Mock RLE/half-size transform: emit 2-byte XOR pair -> 50% size.
        let compressed = parallel_compress_chunks_with(
            &input,
            chunk_size,
            (len / 4) * 3 + 1,
            &mut pool,
            |_state, chunk, scratch| {
                scratch.clear();
                for &b in chunk {
                    scratch.push(b ^ 0xA5);
                }
                // Store every byte; use a mock limit > len below for exact copy,
                // or pack 2:1 when testing threshold. Here test exact roundtrip
                // by giving `max_compressed = len + 1` in the second loop below.
                scratch.len()
            },
        );
        // `len >= (len / 4) * 3 + 1` -> incompressible abort returns `None`.
        assert!(compressed.is_none());

        let compressed = parallel_compress_chunks_with(
            &input,
            chunk_size,
            len + 1,
            &mut pool,
            |_state, chunk, scratch| {
                scratch.clear();
                scratch.extend(chunk.iter().map(|&b| b ^ 0xA5));
                scratch.len()
            },
        )
        .expect("expected mock compression to succeed under generous threshold");

        let restored =
            parallel_decompress_chunks_uninit_with(&compressed, &mut pool, |_state, src, dst| {
                assert_eq!(src.len(), dst.len());
                for (&b, slot) in src.iter().zip(dst.iter_mut()) {
                    slot.write(b ^ 0xA5);
                }
                Ok(src.len())
            })
            .unwrap();
        assert_eq!(restored, input);

        // Error & short-write paths must drop uninit `Vec<u8>` cleanly without
        // calling `set_len` (sound under Miri).
        let short_err =
            parallel_decompress_chunks_uninit_with(&compressed, &mut pool, |_state, src, dst| {
                let half = src.len() / 2;
                for (&b, slot) in src[..half].iter().zip(dst[..half].iter_mut()) {
                    slot.write(b ^ 0xA5);
                }
                Ok(half)
            });
        assert!(short_err.is_err());

        let explicit_err =
            parallel_decompress_chunks_uninit_with(&compressed, &mut pool, |_state, _src, _dst| {
                bail!("synthetic decode error")
            });
        assert!(explicit_err.is_err());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dormant_shadow_zstd_roundtrip_hashes_prescreen_incompressible_and_resize() {
    let mut comp1 = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp4 = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // 1. Small buffer (< MIN_DORMANT_COMPRESS_BYTES) is never compressed.
    let mut tiny = ShadowBuffer::from_pixels(vec![0x11u8; MIN_DORMANT_COMPRESS_BYTES - 4]);
    assert!(!tiny.is_dormant_compressible());
    assert!(!tiny.compress_dormant(&mut comp4));
    assert!(!tiny.is_compressed());
    assert_eq!(tiny.compressed_bytes(), None);

    // 2. Incompressible noise buffer (>= 1 MiB) stays Raw, sets incompressible
    //    so retries skip immediately, and clears incompressible on pixel update.
    let mut noise = vec![0u8; MIN_DORMANT_COMPRESS_BYTES + 1234];
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in noise.as_chunks_mut::<8>().0 {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    let mut sh_noise = ShadowBuffer::from_pixels(noise.clone());
    assert!(sh_noise.is_dormant_compressible());
    assert!(!sh_noise.compress_dormant(&mut comp4));
    assert!(!sh_noise.is_compressed());
    assert!(!sh_noise.is_dormant_compressible());
    assert_eq!(sh_noise.pixels(), noise.as_slice());
    // Mutating clears the incompressible flag.
    sh_noise.pixels_mut().fill(0x2A);
    assert!(sh_noise.is_dormant_compressible());
    assert!(sh_noise.compress_dormant(&mut comp4));
    assert!(sh_noise.is_compressed());
    assert_eq!(sh_noise.len(), noise.len());
    assert!(sh_noise.compressed_bytes().unwrap() < 4096);
    assert_eq!(
        sh_noise.ensure_raw(&mut comp1),
        vec![0x2Au8; noise.len()].as_slice()
    );
    assert!(!sh_noise.is_compressed());

    // 3. Full-frame -> compress -> preserved `ShadowQuadHashes` -> unchanged
    //    pre-screen (stays compressed!) -> dirty wake -> bit-exact incremental
    //    diff + resize without decompress across Xrgb8888 & Argb8888 and 1T/4T.
    //    Non-128-multiple dimensions with row-stride padding (`533x519`, stride `+16 B`).
    let w = 533usize;
    let h = 519usize;
    let stride = (w + 4) * 4;
    let byte_len = h * stride;
    assert!(byte_len >= MIN_DORMANT_COMPRESS_BYTES);
    let n_qy = h.div_ceil(SUBTILE_H);

    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let mut f0 = vec![0u8; byte_len];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                f0[off] = ((x / 16) * 13 + (y / 16) * 7) as u8;
                f0[off + 1] = ((y / 8) * 11) as u8;
                f0[off + 2] = ((x / 32) * 17) as u8;
                f0[off + 3] = if has_alpha {
                    0x80u8.wrapping_add(((x / 8 + y / 8) & 0x7F) as u8)
                } else {
                    ((x + y) & 0xFF) as u8
                };
            }
        }

        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut canvas = vec![0u8; byte_len];
        let mut shadow = ShadowBuffer::new();

        let p0 = f0.as_ptr();
        let bp0 = unsafe { BufferPointer::new(&p0, byte_len) };
        let mut st0 = None;
        filter_and_compress_full_streaming(
            bp0,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv),
            &mut comp4,
            |s| st0 = Some(s),
        );
        let mut w0 = Vec::new();
        st0.unwrap().framed_write(&mut w0).unwrap();
        let decode = |wire: &[u8],
                      dst: &mut [u8],
                      cli: &mut ClientTileCache,
                      decomp: &mut ShardingDecompressor| {
            let mut cursor = wire;
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut cursor, |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let val = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(val, decomp, dst, Some(cli)).unwrap();
        };
        decode(&w0, &mut canvas, &mut cli, &mut decomp);
        assert_eq!(shadow.valid_band_count(), n_qy);

        // Compress dormant (4T) and verify `ShadowQuadHashes` stayed intact.
        assert!(shadow.compress_dormant(&mut comp4));
        assert!(shadow.is_compressed());
        assert_eq!(shadow.len(), byte_len);
        assert_eq!(shadow.valid_band_count(), n_qy);
        // Already compressed -> second call is a no-op returning false.
        assert!(!shadow.compress_dormant(&mut comp4));

        // Unchanged repaint (with X-byte noise on Xrgb8888): pre-screen
        // proves unchanged WITHOUT decompressing shadow!
        let mut f_same = f0.clone();
        if !has_alpha {
            for y in 0..h {
                f_same[y * stride + 3 * 4 + 3] ^= 0x5A;
            }
        }
        let ps = f_same.as_ptr();
        let bps = unsafe { BufferPointer::new(&ps, byte_len) };
        let mut st_same = None;
        let res_same = filter_and_compress_incremental_streaming(
            bps,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp4,
            |s| st_same = Some(s),
        );
        assert!(res_same.is_unchanged());
        assert!(st_same.is_none());
        assert!(shadow.is_compressed());

        // Grid-aligned unchanged partial band also stays compressed!
        let aligned_band = [RowBand {
            y0: SUBTILE_H as u32,
            y1: (2 * SUBTILE_H) as u32,
        }];
        let res_band = filter_and_compress_incremental_streaming(
            bps,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            Some(&aligned_band),
            &mut shadow,
            Some(&mut srv),
            &mut comp1,
            |_| panic!("expected unchanged"),
        );
        assert!(res_band.is_unchanged());
        assert!(shadow.is_compressed());

        // 1-pixel dirty edit wakes compressed shadow, decompresses bit-exact,
        // keeps `ShadowQuadHashes` valid for Phase-A screening, and emits
        // only 1 cropped dirty tile!
        let mut f1 = f0.clone();
        f1[150 * stride + 200 * 4] ^= 0x77;
        let p1 = f1.as_ptr();
        let bp1 = unsafe { BufferPointer::new(&p1, byte_len) };
        let mut st1 = None;
        let res1 = filter_and_compress_incremental_streaming(
            bp1,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp4,
            |s| st1 = Some(s),
        );
        assert!(!shadow.is_compressed());
        assert_eq!(shadow.valid_band_count(), n_qy);
        assert_eq!(res1.dirty_tiles.len(), 1);
        let mut w1 = Vec::new();
        st1.unwrap().framed_write(&mut w1).unwrap();
        decode(&w1, &mut canvas, &mut cli, &mut decomp);
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                assert_eq!(canvas[off..off + 3], f1[off..off + 3]);
                if has_alpha {
                    assert_eq!(canvas[off + 3], f1[off + 3]);
                }
            }
        }

        // Re-compress (1T) then overwrite with a smaller full frame (resize):
        // must drop compressed storage cleanly without decompressing.
        assert!(shadow.compress_dormant(&mut comp1));
        assert!(shadow.is_compressed());
        let small_meta = BufferMetadata {
            width: 128,
            height: 128,
            stride: 128 * 4,
            format,
        };
        let small_len = 128 * 128 * 4;
        let f_small = vec![0x33u8; small_len];
        let p_sm = f_small.as_ptr();
        let bp_sm = unsafe { BufferPointer::new(&p_sm, small_len) };
        let mut st_sm = None;
        filter_and_compress_full_streaming(
            bp_sm,
            1,
            1,
            small_meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv),
            &mut comp4,
            |s| st_sm = Some(s),
        );
        drop(st_sm);
        assert!(!shadow.is_compressed());
        assert_eq!(shadow.pixels(), f_small.as_slice());
    }
}
#[test]
#[cfg_attr(miri, ignore)]
fn test_motion_bypass_triggers_after_k_and_settles_immediately() {
    with_test_codec(|compressor, decompressor| {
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

        let make_unique_frame = |seed: u32| -> Vec<u8> {
            let mut frame = vec![0u8; len];
            let mut st = seed.wrapping_mul(0x9E37_79B9).wrapping_add(1);
            for y in 0..h {
                for x in 0..w {
                    // High-entropy non-solid, non-repeating pattern so every
                    // tile misses and CopyRect never matches.
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let off = y * stride + x * 4;
                    frame[off] = ((x as u32).wrapping_mul(3) ^ (st >> 24)) as u8;
                    frame[off + 1] = ((y as u32).wrapping_mul(5) ^ (st >> 16)) as u8;
                    frame[off + 2] = ((seed.wrapping_mul(29)) ^ (st >> 8)) as u8;
                    frame[off + 3] = 0xFF;
                }
            }
            frame
        };

        let roundtrip = |stream: StreamingCompressedTiles,
                         decomp: &mut ShardingDecompressor,
                         canvas: &mut [u8],
                         cli: &mut ClientTileCache|
         -> (usize, usize) {
            let mut wire = Vec::new();
            stream.framed_write(&mut wire).unwrap();
            let mut rdr = wire.as_slice();
            let mut rx_stream = None;
            CompressedTileStream::read_from_stream(&mut rdr, |s| {
                rx_stream = Some(s);
                Ok(())
            })
            .unwrap();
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
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            (hits, puts)
        };

        for mode in [
            CompressionMode::Lossless,
            CompressionMode::Hybrid {
                quality: JpegQuality::new(85).unwrap(),
                subsamp: JpegSubsamp::Sub420,
            },
        ] {
            let mut srv = ServerTileCache::new();
            let mut cli = ClientTileCache::new();
            let mut shadow = ShadowBuffer::new();
            let mut canvas = vec![0u8; len];

            // Frame 0: full frame initializes shadow and seeds quad_hashes.
            let f0 = make_unique_frame(0);
            let mut s0 = None;
            let p0 = f0.as_ptr();
            let bp0 = unsafe { BufferPointer::new(&p0, len) };
            filter_and_compress_full_streaming(
                bp0,
                1,
                1,
                meta,
                mode,
                Some(&mut shadow),
                Some(&mut srv),
                compressor,
                |s| s0 = Some(s),
            );
            let (_, puts0) = roundtrip(s0.unwrap(), decompressor, &mut canvas, &mut cli);
            assert_eq!(puts0, 4);
            assert!(!shadow.is_cache_admission_bypassed());
            assert_eq!(shadow.valid_band_count(), h.div_ceil(SUBTILE_H));

            // Incremental churn frames 1..=K: all K frames admit into L2;
            // bypass activates strictly after the K-th consecutive churn frame.
            let k = usize::from(MOTION_BYPASS_STREAK_THRESHOLD);
            for f in 1..=k {
                let frame = make_unique_frame(f as u32);
                let mut st = None;
                let ptr = frame.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                filter_and_compress_incremental_streaming(
                    bp,
                    1,
                    1,
                    meta,
                    mode,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    compressor,
                    |s| st = Some(s),
                );
                let (hits, puts) = roundtrip(st.unwrap(), decompressor, &mut canvas, &mut cli);
                assert_eq!(hits, 0, "frame {f} mode {mode:?}");
                assert_eq!(puts, 4, "frame {f} should still admit before bypass");
                assert_eq!(
                    shadow.is_cache_admission_bypassed(),
                    f == k,
                    "bypass flag mismatch at frame {f}"
                );
                if mode == CompressionMode::Lossless {
                    assert_canvas_matches_frame(&canvas, &frame, meta, 0);
                }
            }

            let occ_at_bypass = srv.occupied_slots();
            let bytes_at_bypass = srv.used_bytes();
            let ghost_at_bypass = srv.ghost_len();

            // Frames K+1..=K+12: bypassed -> zero CachePuts, flat L2 occupancy
            // and bytes, zero ghost growth, exact lockstep, valid quad_hashes.
            let mut last_frame = Vec::new();
            for f in (k + 1)..=(k + 12) {
                let frame = make_unique_frame(f as u32);
                let mut st = None;
                let ptr = frame.as_ptr();
                let bp = unsafe { BufferPointer::new(&ptr, len) };
                filter_and_compress_incremental_streaming(
                    bp,
                    1,
                    1,
                    meta,
                    mode,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    compressor,
                    |s| st = Some(s),
                );
                let (hits, puts) = roundtrip(st.unwrap(), decompressor, &mut canvas, &mut cli);
                assert_eq!(hits, 0);
                assert_eq!(puts, 0, "bypassed frame {f} must emit 0 CachePuts");
                assert!(shadow.is_cache_admission_bypassed());
                assert_eq!(srv.occupied_slots(), occ_at_bypass);
                assert_eq!(srv.used_bytes(), bytes_at_bypass);
                assert_eq!(srv.ghost_len(), ghost_at_bypass);
                assert_eq!(srv.occupied_slots(), cli.occupied_slots());
                assert_eq!(srv.used_bytes(), cli.used_bytes());
                assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
                if mode == CompressionMode::Lossless {
                    assert_canvas_matches_frame(&canvas, &frame, meta, 0);
                }
                last_frame = frame;
            }
            // `ShadowQuadHashes` stays synchronized throughout bypass on hw-AES tiers.
            let expected_valid_bands = if tile_hash::has_hw_aes() {
                h.div_ceil(SUBTILE_H)
            } else {
                0
            };
            assert_eq!(shadow.valid_band_count(), expected_valid_bands);

            // First calm/settle frame (1 quadrant modified = 6.25% < 80% dirty):
            // immediately clears bypass BEFORE plan_frame and admits into L2.
            let mut settle = last_frame;
            for y in 0..128 {
                for x in 0..128 {
                    let off = y * stride + x * 4;
                    settle[off] ^= 0x5A;
                    settle[off + 1] = settle[off + 1].wrapping_add(77);
                }
            }
            let mut s_settle = None;
            let ps = settle.as_ptr();
            let bps = unsafe { BufferPointer::new(&ps, len) };
            filter_and_compress_incremental_streaming(
                bps,
                1,
                1,
                meta,
                mode,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| s_settle = Some(s),
            );
            let (_, puts_settle) =
                roundtrip(s_settle.unwrap(), decompressor, &mut canvas, &mut cli);
            assert!(
                !shadow.is_cache_admission_bypassed(),
                "first calm frame must immediately clear bypass"
            );
            assert_eq!(
                puts_settle, 1,
                "first calm frame must immediately admit settled tile into L2"
            );
            assert_eq!(srv.occupied_slots(), occ_at_bypass + 1);
            assert_eq!(srv.occupied_slots(), cli.occupied_slots());
            assert_eq!(srv.used_bytes(), cli.used_bytes());
            assert_eq!(shadow.valid_band_count(), expected_valid_bands);

            // Subsequent unchanged frame screened against `ShadowQuadHashes` emits 0 tiles.
            let mut s_unch = None;
            let res_unch = filter_and_compress_incremental_streaming(
                bps,
                1,
                1,
                meta,
                mode,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| s_unch = Some(s),
            );
            assert!(res_unch.is_unchanged());
            assert!(s_unch.is_none());
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_motion_bypass_protects_background_tab_mixed_overlay_and_8tab_switching() {
    with_test_codec(|compressor, decompressor| {
        // 512x768 surface: 128px top static chrome (16.7%) + 640px animated
        // interior (83.3% >= 80%), 6 full 256x256 tiles per frame.
        let w = 512usize;
        let h = 768usize;
        let stride = w * 4;
        let len = h * stride;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        let make_frame = |seed: u32| -> Vec<u8> {
            let mut frame = vec![0u8; len];
            let mut st = seed.wrapping_mul(0x85EB_CA6B).wrapping_add(17);
            for y in 0..h {
                for x in 0..w {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let off = y * stride + x * 4;
                    frame[off] = ((x as u32).wrapping_mul(7) ^ (st >> 24)) as u8;
                    frame[off + 1] = ((y as u32).wrapping_mul(11) ^ (st >> 16)) as u8;
                    frame[off + 2] = (seed.wrapping_mul(37) ^ (st >> 8)) as u8;
                    frame[off + 3] = 0xFF;
                }
            }
            frame
        };

        let roundtrip = |stream: StreamingCompressedTiles,
                         decomp: &mut ShardingDecompressor,
                         canvas: &mut [u8],
                         cli: &mut ClientTileCache|
         -> (usize, usize) {
            let mut wire = Vec::new();
            stream.framed_write(&mut wire).unwrap();
            let mut rdr = wire.as_slice();
            let mut rx_stream = None;
            CompressedTileStream::read_from_stream(&mut rdr, |s| {
                rx_stream = Some(s);
                Ok(())
            })
            .unwrap();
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
            let validated =
                ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
            decompress_and_unfilter_streaming(validated, decomp, canvas, Some(cli)).unwrap();
            (hits, puts)
        };

        // 1. Multi-window `Small` protection & same-surface return to cached tab:
        //    Budget fits ~12 frames (72 slots) so 30 unbypassed motion frames
        //    would overflow L2 and evict 1-visit Tab A, while bypass caps motion
        //    at 1 full + 8 inc = 9 frames (54 slots), keeping Tab A 100% resident!
        let tight_cfg = TileCacheConfig::new(64 * 1024 * 1024, 72).unwrap();
        let mut srv = ServerTileCache::with_config(tight_cfg);
        let mut cli = ClientTileCache::with_budgets(0, tight_cfg);
        let mut sh_a = ShadowBuffer::new();
        let mut sh_b = ShadowBuffer::new();
        let mut canvas_a = vec![0u8; len];
        let mut canvas_b = vec![0u8; len];

        let tab_a = make_frame(100);
        let mut sa = None;
        let pa = tab_a.as_ptr();
        let bpa = unsafe { BufferPointer::new(&pa, len) };
        filter_and_compress_full_streaming(
            bpa,
            1,
            10,
            meta,
            CompressionMode::Lossless,
            Some(&mut sh_a),
            Some(&mut srv),
            compressor,
            |s| sa = Some(s),
        );
        roundtrip(sa.unwrap(), decompressor, &mut canvas_a, &mut cli);

        // Window B streams 30 full-motion frames (1 full + 29 incremental).
        let m0 = make_frame(200);
        let mut sb0 = None;
        let pm0 = m0.as_ptr();
        let bpm0 = unsafe { BufferPointer::new(&pm0, len) };
        filter_and_compress_full_streaming(
            bpm0,
            1,
            20,
            meta,
            CompressionMode::Lossless,
            Some(&mut sh_b),
            Some(&mut srv),
            compressor,
            |s| sb0 = Some(s),
        );
        roundtrip(sb0.unwrap(), decompressor, &mut canvas_b, &mut cli);
        for i in 1..30u32 {
            let mf = make_frame(200 + i);
            let mut sb = None;
            let pm = mf.as_ptr();
            let bpm = unsafe { BufferPointer::new(&pm, len) };
            filter_and_compress_incremental_streaming(
                bpm,
                1,
                20,
                meta,
                CompressionMode::Lossless,
                None,
                &mut sh_b,
                Some(&mut srv),
                compressor,
                |s| sb = Some(s),
            );
            let (_, puts) = roundtrip(sb.unwrap(), decompressor, &mut canvas_b, &mut cli);
            if i as usize > usize::from(MOTION_BYPASS_STREAK_THRESHOLD) {
                assert_eq!(puts, 0, "Window B frame {i} should be bypassed");
            }
        }
        assert!(sh_b.is_cache_admission_bypassed());
        assert_eq!(srv.ghost_len(), 0);
        assert!(srv.occupied_slots() <= 60);

        // Returning to Tab A on the SAME bypassed surface `sh_b` STILL hits 100%
        // and immediately clears bypass!
        let mut s_ret = None;
        filter_and_compress_incremental_streaming(
            bpa,
            1,
            20,
            meta,
            CompressionMode::Lossless,
            None,
            &mut sh_b,
            Some(&mut srv),
            compressor,
            |s| s_ret = Some(s),
        );
        let (ret_hits, ret_puts) = roundtrip(s_ret.unwrap(), decompressor, &mut canvas_b, &mut cli);
        assert_eq!(ret_hits, 6, "Tab A must survive in Small and hit 100%");
        assert_eq!(ret_puts, 0);
        assert!(
            !sh_b.is_cache_admission_bypassed(),
            "100% cache hit return must immediately exit bypass"
        );
        assert_canvas_matches_frame(&canvas_b, &tab_a, meta, 0);

        // 2. Mixed window (16.7% static chrome + 83.3% animated interior) with
        //    re-appearing cached overlay tiles during active bypass.
        let mut srv_m = ServerTileCache::new();
        let mut cli_m = ClientTileCache::new();
        let mut sh_m = ShadowBuffer::new();
        let mut canvas_m = vec![0u8; len];
        let chrome = make_frame(500);
        let overlay_band_start = 512 * stride;
        let overlay_band_end = 768 * stride;
        let overlay_src = make_frame(501);
        let compose_mixed = |seed: u32, with_overlay: bool| -> Vec<u8> {
            let mut f = make_frame(seed);
            f[..128 * stride].copy_from_slice(&chrome[..128 * stride]);
            if with_overlay {
                f[overlay_band_start..overlay_band_end]
                    .copy_from_slice(&overlay_src[overlay_band_start..overlay_band_end]);
            }
            f
        };
        let mf0 = compose_mixed(600, true);
        let mut sm0 = None;
        let pmf0 = mf0.as_ptr();
        let bpmf0 = unsafe { BufferPointer::new(&pmf0, len) };
        filter_and_compress_full_streaming(
            bpmf0,
            1,
            30,
            meta,
            CompressionMode::Lossless,
            Some(&mut sh_m),
            Some(&mut srv_m),
            compressor,
            |s| sm0 = Some(s),
        );
        roundtrip(sm0.unwrap(), decompressor, &mut canvas_m, &mut cli_m);
        for i in 1..=(u32::from(MOTION_BYPASS_STREAK_THRESHOLD) + 3) {
            let mf = compose_mixed(600 + i, false);
            let mut sm = None;
            let pm = mf.as_ptr();
            let bpm = unsafe { BufferPointer::new(&pm, len) };
            let res = filter_and_compress_incremental_streaming(
                bpm,
                1,
                30,
                meta,
                CompressionMode::Lossless,
                None,
                &mut sh_m,
                Some(&mut srv_m),
                compressor,
                |s| sm = Some(s),
            );
            // Top 128px static chrome must stay clean (0 tiles intersecting y < 128).
            assert!(
                res.dirty_tiles.iter().all(|r| r.y >= 128),
                "static chrome unexpectedly marked dirty"
            );
            roundtrip(sm.unwrap(), decompressor, &mut canvas_m, &mut cli_m);
        }
        assert!(
            sh_m.is_cache_admission_bypassed(),
            "83.3% motion mixed window must engage admission bypass"
        );
        // Re-show cached overlay tiles while bypass is active: overlay tiles hit!
        let mf_ov = compose_mixed(700, true);
        let mut sm_ov = None;
        let pov = mf_ov.as_ptr();
        let bpov = unsafe { BufferPointer::new(&pov, len) };
        filter_and_compress_incremental_streaming(
            bpov,
            1,
            30,
            meta,
            CompressionMode::Lossless,
            None,
            &mut sh_m,
            Some(&mut srv_m),
            compressor,
            |s| sm_ov = Some(s),
        );
        let (ov_hits, ov_puts) = roundtrip(sm_ov.unwrap(), decompressor, &mut canvas_m, &mut cli_m);
        assert_eq!(
            ov_hits, 2,
            "cached overlay tiles must still hit during active bypass"
        );
        assert_eq!(ov_puts, 0, "miss tiles on bypassed frame emit 0 puts");
        assert_canvas_matches_frame(&canvas_m, &mf_ov, meta, 0);

        // 3. Multi-tab safety: 8 completely disjoint 0%-overlap incremental tabs
        //    must ALL admit on Pass 1 and hit 100% on Pass 2!
        let mut srv_t = ServerTileCache::new();
        let mut cli_t = ClientTileCache::new();
        let mut sh_t = ShadowBuffer::new();
        let mut canvas_t = vec![0u8; len];
        let init_tab = make_frame(900);
        let mut st0 = None;
        let pit = init_tab.as_ptr();
        let bpit = unsafe { BufferPointer::new(&pit, len) };
        filter_and_compress_full_streaming(
            bpit,
            1,
            40,
            meta,
            CompressionMode::Lossless,
            Some(&mut sh_t),
            Some(&mut srv_t),
            compressor,
            |s| st0 = Some(s),
        );
        roundtrip(st0.unwrap(), decompressor, &mut canvas_t, &mut cli_t);

        let tabs: Vec<Vec<u8>> = (0..8u32).map(|i| make_frame(1000 + i)).collect();
        for (i, tab) in tabs.iter().enumerate() {
            let mut st = None;
            let ptr = tab.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            filter_and_compress_incremental_streaming(
                bp,
                1,
                40,
                meta,
                CompressionMode::Lossless,
                None,
                &mut sh_t,
                Some(&mut srv_t),
                compressor,
                |s| st = Some(s),
            );
            let (_, puts) = roundtrip(st.unwrap(), decompressor, &mut canvas_t, &mut cli_t);
            assert_eq!(puts, 6, "tab {i} must be admitted on Pass 1");
        }
        // Pass 2: every single one of the 8 tabs hits 100%!
        for (i, tab) in tabs.iter().enumerate() {
            let mut st = None;
            let ptr = tab.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            filter_and_compress_incremental_streaming(
                bp,
                1,
                40,
                meta,
                CompressionMode::Lossless,
                None,
                &mut sh_t,
                Some(&mut srv_t),
                compressor,
                |s| st = Some(s),
            );
            let (hits, puts) = roundtrip(st.unwrap(), decompressor, &mut canvas_t, &mut cli_t);
            assert_eq!(hits, 6, "tab {i} must hit 100% on Pass 2");
            assert_eq!(puts, 0);
            assert_canvas_matches_frame(&canvas_t, tab, meta, 0);
        }
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_motion_bypass_guards_padded_stride_and_lifecycle_resets() {
    with_test_codec(|compressor, _decompressor| {
        // Over-padded stride (`2 * width * 4`) to verify dirty ratio uses
        // visible `width * height` rather than padded `stride / 4 * height`.
        let w = 256usize;
        let h = 256usize;
        let stride = w * 8;
        let len = h * stride;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };

        let make_padded = |seed: u32, solid: Option<[u8; 4]>| -> Vec<u8> {
            let mut frame = vec![0u8; len];
            let mut st = seed.wrapping_mul(0x9E37_79B9).wrapping_add(3);
            for y in 0..h {
                for x in 0..w {
                    let off = y * stride + x * 4;
                    if let Some(px) = solid {
                        frame[off..off + 4].copy_from_slice(&px);
                    } else {
                        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        frame[off] = (st >> 24) as u8;
                        frame[off + 1] = (st >> 16) as u8;
                        frame[off + 2] = (st >> 8) as u8;
                        frame[off + 3] = 0xFF;
                    }
                }
            }
            frame
        };

        let mut srv = ServerTileCache::new();
        let mut shadow = ShadowBuffer::new();
        let f0 = make_padded(0, None);
        let p0 = f0.as_ptr();
        let bp0 = unsafe { BufferPointer::new(&p0, len) };
        let mut s0 = None;
        filter_and_compress_full_streaming(
            bp0,
            1,
            50,
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv),
            compressor,
            |s| s0 = Some(s),
        );
        let _: Vec<_> = s0.unwrap().tiles.into_iter().collect();

        // 1. Solid-only full-screen color flashes NEVER trigger bypass.
        for i in 1..=(u32::from(MOTION_BYPASS_STREAK_THRESHOLD) + 4) {
            let f = make_padded(i, Some([i as u8, 20, 30, 255]));
            let ptr = f.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                1,
                50,
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            let _: Vec<_> = st.unwrap().tiles.into_iter().collect();
            assert!(!shadow.is_cache_admission_bypassed());
        }

        // 2. Padded stride still engages bypass after K unique churn frames.
        for i in 1..=u32::from(MOTION_BYPASS_STREAK_THRESHOLD) {
            let f = make_padded(100 + i, None);
            let ptr = f.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                1,
                50,
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut srv),
                compressor,
                |s| st = Some(s),
            );
            let _: Vec<_> = st.unwrap().tiles.into_iter().collect();
        }
        assert!(
            shadow.is_cache_admission_bypassed(),
            "over-padded stride must still measure dirty area against visible width*height"
        );

        // 3. `pixels_mut()` and `clear()` and `reset_for_peer()` reset bypass.
        let mut clone1 = shadow.clone();
        assert!(clone1.is_cache_admission_bypassed());
        let _ = clone1.pixels_mut();
        assert!(!clone1.is_cache_admission_bypassed());

        let mut clone2 = shadow.clone();
        clone2.clear();
        assert!(!clone2.is_cache_admission_bypassed());

        // 4. `ServerTileCache::reset_for_peer()` clears cache to cold -> next
        //    frame resets bypass and admits into the fresh cache.
        srv.reset_for_peer();
        let f_after_reset = make_padded(500, None);
        let ptr = f_after_reset.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, len) };
        let mut st_reset = None;
        filter_and_compress_incremental_streaming(
            bp,
            1,
            50,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            compressor,
            |s| st_reset = Some(s),
        );
        let puts_after_reset = st_reset
            .unwrap()
            .tiles
            .into_iter()
            .filter(|t| t.cache_put.is_some())
            .count();
        assert_eq!(puts_after_reset, 1);
        assert!(!shadow.is_cache_admission_bypassed());

        // 5. Dormant shadow compression resets active bypass.
        let big_w = 512usize;
        let big_h = 512usize;
        let big_stride = big_w * 4;
        let big_len = big_h * big_stride;
        let big_meta = BufferMetadata {
            width: big_w as i32,
            height: big_h as i32,
            stride: big_stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mut sh_big = ShadowBuffer::new();
        let mut srv_big = ServerTileCache::new();
        // Compressible (text-like repeated rows) unique frames >= 1 MiB.
        let make_compressible = |seed: u8| -> Vec<u8> {
            let mut f = vec![0u8; big_len];
            for y in 0..big_h {
                let row = &mut f[y * big_stride..(y + 1) * big_stride];
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = seed.wrapping_add(((x / 8) ^ (y / 16)) as u8);
                    *px = [v, v.wrapping_add(13), seed, 0xFF];
                }
            }
            f
        };
        let bf0 = make_compressible(0);
        let pbf0 = bf0.as_ptr();
        let bpbf0 = unsafe { BufferPointer::new(&pbf0, big_len) };
        let mut sbf0 = None;
        filter_and_compress_full_streaming(
            bpbf0,
            1,
            60,
            big_meta,
            CompressionMode::Lossless,
            Some(&mut sh_big),
            Some(&mut srv_big),
            compressor,
            |s| sbf0 = Some(s),
        );
        let _: Vec<_> = sbf0.unwrap().tiles.into_iter().collect();
        for i in 1..=MOTION_BYPASS_STREAK_THRESHOLD {
            let bf = make_compressible(i.wrapping_mul(17));
            let ptr = bf.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, big_len) };
            let mut st = None;
            filter_and_compress_incremental_streaming(
                bp,
                1,
                60,
                big_meta,
                CompressionMode::Lossless,
                None,
                &mut sh_big,
                Some(&mut srv_big),
                compressor,
                |s| st = Some(s),
            );
            let _: Vec<_> = st.unwrap().tiles.into_iter().collect();
        }
        assert!(sh_big.is_cache_admission_bypassed());
        assert!(sh_big.compress_dormant(compressor));
        assert!(!sh_big.is_cache_admission_bypassed());

        // 6. Vertical scrolling (`CopyRect` leaving < 80% dirty strip) NEVER
        //    triggers bypass even across > K consecutive scroll frames.
        let scroll_w = 512usize;
        let scroll_h = 512usize;
        let scroll_stride = scroll_w * 4;
        let scroll_len = scroll_h * scroll_stride;
        let scroll_meta = BufferMetadata {
            width: scroll_w as i32,
            height: scroll_h as i32,
            stride: scroll_stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let tall_h = scroll_h + 16 * 32;
        let tall = make_textured_document(scroll_w, tall_h, scroll_stride, BufferFormat::Xrgb8888);
        let mut sh_sc = ShadowBuffer::new();
        let mut srv_sc = ServerTileCache::new();
        let p_sc0 = tall.as_ptr();
        let bp_sc0 = unsafe { BufferPointer::new(&p_sc0, scroll_len) };
        let mut ssc0 = None;
        filter_and_compress_full_streaming(
            bp_sc0,
            1,
            70,
            scroll_meta,
            CompressionMode::Lossless,
            Some(&mut sh_sc),
            Some(&mut srv_sc),
            compressor,
            |s| ssc0 = Some(s),
        );
        let _: Vec<_> = ssc0.unwrap().tiles.into_iter().collect();
        for step in 1..=(usize::from(MOTION_BYPASS_STREAK_THRESHOLD) + 4) {
            let start = step * 32 * scroll_stride;
            let view = &tall[start..start + scroll_len];
            let ptr = view.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, scroll_len) };
            let mut st = None;
            let res = filter_and_compress_incremental_streaming(
                bp,
                1,
                70,
                scroll_meta,
                CompressionMode::Lossless,
                None,
                &mut sh_sc,
                Some(&mut srv_sc),
                compressor,
                |s| st = Some(s),
            );
            let _: Vec<_> = st.unwrap().tiles.into_iter().collect();
            assert!(
                !res.copy_rects.is_empty(),
                "scroll step {step} expected CopyRect"
            );
            assert!(
                !sh_sc.is_cache_admission_bypassed(),
                "scroll step {step} must never trigger motion bypass"
            );
        }
    });
}

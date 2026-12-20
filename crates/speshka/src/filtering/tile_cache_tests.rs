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

use proptest::prelude::ProptestConfig;
use proptest::prelude::any;
use proptest::proptest;

use super::*;
use crate::filtering::band_dict::BAND_DICT_MIN_RAW_BYTES;
use crate::format::AlphaChannel;
use crate::format::BandDictMeta;
use crate::format::EncodedBytes;
use crate::format::JpegQuality;
use crate::format::L2_SLOT_OVERHEAD_BYTES;
use crate::format::LeafPayload;
use crate::format::MAX_TILE_CACHE_L2_BYTES;
use crate::format::MAX_TILE_CACHE_SLOTS;
use crate::format::MAX_WIRE_TILE_CACHE_SLOTS;
use crate::format::SubTile;
use crate::format::TilePayload;

fn make_hash(id: u64) -> TileHash {
    let mut h = [0u8; 16];
    h[..8].copy_from_slice(&id.to_le_bytes());
    h[8..16].copy_from_slice(&id.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
    h
}

fn make_scan(id: u64) -> TileHashResult {
    TileHashResult {
        hash: make_hash(id),
        meta: RectScanMeta::UNKNOWN,
    }
}

fn make_synthetic_payload(id: u64, raw_len: usize) -> TilePayload {
    assert!(raw_len >= 2);
    let mut data = vec![0u8; raw_len - 1];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (id as u8).wrapping_add(i as u8);
    }
    TilePayload::Leaf(LeafPayload::Jpeg {
        quality: JpegQuality::new(90).unwrap(),
        data,
        alpha: AlphaChannel::Omitted,
    })
}

/// Drives one synthetic frame through `ServerTileCache::plan_frame` ->
/// `ServerTileCache::commit_frame` and lockstep `ClientTileCache::commit_frame_s3fifo`,
/// asserting exact S3-FIFO state parity on every single frame.
fn drive_synthetic_frame(
    srv: &mut ServerTileCache,
    cli: &mut ClientTileCache,
    tile_ids: &[u64],
    raw_payload_bytes: usize,
    has_alpha: bool,
) -> (usize, usize, Vec<CachePut>) {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let entries: Vec<BaseScanEntry> = (0..tile_ids.len())
        .map(|i| BaseScanEntry::Strip1D { rect, slot_idx: i })
        .collect();
    let scans: Vec<TileHashResult> = tile_ids.iter().map(|&id| make_scan(id)).collect();

    let plan = srv.plan_frame(&entries, None, &scans, has_alpha, CompressionMode::Lossless);
    if let Some(reset) = plan.reset_tile_cache {
        cli.apply_header_ops(Some(reset), &[]).unwrap();
    }

    let n = plan.tile_rects.len();
    let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();
    let mut hits = 0usize;
    let mut puts = Vec::new();
    for (tile_idx, action) in plan.actions.iter().enumerate() {
        match *action {
            TileCacheAction::Hit(hit_ref) => {
                hits += 1;
                hit_refs[tile_idx].store(hit_ref.to_u24().unwrap() + 1, Ordering::Relaxed);
            },
            TileCacheAction::Put(put) => {
                let payload = make_synthetic_payload(tile_ids[tile_idx], raw_payload_bytes);
                let l2_bytes = payload.l2_cached_bytes();
                put_results[tile_idx].store(pack_put_result(l2_bytes, 0), Ordering::Relaxed);
                frame_puts[tile_idx] = Some(FramePut {
                    put,
                    rect: plan.tile_rects[tile_idx],
                    payload,
                });
                puts.push(put);
            },
            TileCacheAction::Solid(_) | TileCacheAction::Uncached => {},
        }
    }
    let put_count = puts.len();
    srv.commit_frame(&plan, &put_results, has_alpha, CompressionMode::Lossless);
    cli.commit_frame_s3fifo(&hit_refs, frame_puts, has_alpha)
        .unwrap();

    assert_eq!(srv.occupied_slots(), cli.occupied_slots());
    assert_eq!(srv.used_bytes(), cli.used_bytes());
    assert_eq!(srv.small_slots(), cli.small_slots());
    assert_eq!(srv.main_slots(), cli.main_slots());
    assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
    assert!(srv.used_bytes() <= srv.config().l2_budget_bytes as usize);
    (hits, put_count, puts)
}

fn drive_tile2d_frame(
    srv: &mut ServerTileCache,
    cli: &mut ClientTileCache,
    tiles: &[(TileRect, [u64; 4], u8)],
    raw_payload_bytes: usize,
    has_alpha: bool,
    mode: CompressionMode,
) -> (Vec<TileCacheAction>, Vec<TileRect>) {
    let mut entries = Vec::with_capacity(tiles.len());
    let mut scans = Vec::new();
    for &(rect, qids, _) in tiles {
        let (_, n_quads) = tile_quadrants(rect);
        let mut quad_slots = [0usize; 4];
        for q in 0..n_quads {
            quad_slots[q] = scans.len();
            scans.push(make_scan(qids[q]));
        }
        entries.push(BaseScanEntry::Tile2D {
            rect,
            quad_slots,
            n_quads,
        });
    }

    let plan = srv.plan_frame(&entries, None, &scans, has_alpha, mode);
    if let Some(reset) = plan.reset_tile_cache {
        cli.apply_header_ops(Some(reset), &[]).unwrap();
    }
    let n = plan.tile_rects.len();
    let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();

    for (tile_idx, action) in plan.actions.iter().enumerate() {
        match *action {
            TileCacheAction::Hit(hit_ref) => {
                hit_refs[tile_idx].store(hit_ref.to_u24().unwrap() + 1, Ordering::Relaxed);
            },
            TileCacheAction::Put(put) => {
                let promo_mask = tiles
                    .iter()
                    .find(|&&(r, ..)| r == plan.tile_rects[tile_idx])
                    .map_or(0, |t| t.2);
                let payload = make_synthetic_payload(tile_idx as u64 + 1, raw_payload_bytes);
                put_results[tile_idx].store(
                    pack_put_result(payload.l2_cached_bytes(), promo_mask),
                    Ordering::Relaxed,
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
    srv.commit_frame(&plan, &put_results, has_alpha, mode);
    cli.commit_frame_s3fifo(&hit_refs, frame_puts, has_alpha)
        .unwrap();
    assert_eq!(srv.occupied_slots(), cli.occupied_slots());
    assert_eq!(srv.used_bytes(), cli.used_bytes());
    assert_eq!(srv.small_slots(), cli.small_slots());
    assert_eq!(srv.main_slots(), cli.main_slots());
    assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
    assert!(srv.used_bytes() <= srv.config().l2_budget_bytes as usize);
    (plan.actions, plan.tile_rects)
}

#[test]
fn test_tile_cache_config_and_hit_ref_validation() {
    assert!(!TileCacheConfig::DISABLED.is_enabled());
    assert!(TileCacheConfig::DEFAULT.is_enabled());
    assert!(TileCacheConfig::DISABLED.validate().is_ok());
    assert!(TileCacheConfig::new(0, 1).is_err());
    assert!(TileCacheConfig::new(1024, 0).is_err());
    assert!(TileCacheConfig::new(MAX_TILE_CACHE_L2_BYTES as u32 + 1, 64).is_err());
    assert!(TileCacheConfig::new(1024, MAX_TILE_CACHE_SLOTS as u32 + 1).is_err());

    let clamped = TileCacheConfig {
        l2_budget_bytes: u32::MAX,
        max_slots: u32::MAX,
    }
    .clamped();
    assert_eq!(clamped.l2_budget_bytes as usize, MAX_TILE_CACHE_L2_BYTES);
    assert_eq!(clamped.max_slots as usize, MAX_TILE_CACHE_SLOTS);

    for region in [
        CacheHitRegion::Full,
        CacheHitRegion::TopLeft,
        CacheHitRegion::TopRight,
        CacheHitRegion::BottomLeft,
        CacheHitRegion::BottomRight,
    ] {
        let hit = CacheHitRef {
            slot_id: MAX_WIRE_TILE_CACHE_SLOTS as u32 - 1,
            region,
        };
        let packed = hit.to_u24().unwrap();
        assert_eq!(CacheHitRef::from_u24(packed).unwrap(), hit);
    }

    assert!(CacheHitRef::from_u24(0x0100_0000).is_err());
    assert!(CacheHitRef::from_u24(7u32 << 21).is_err());
    assert!(
        CacheHitRef {
            slot_id: MAX_WIRE_TILE_CACHE_SLOTS as u32,
            region: CacheHitRegion::Full,
        }
        .to_u24()
        .is_err()
    );
    assert!(
        CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::TopLeft,
        }
        .validate_for_rect(TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 128,
        })
        .is_err()
    );
}

#[test]
fn test_s3fifo_scan_resistance_ghost_promotion_and_lru_comparison() {
    let raw_len = 128usize;
    let tile_cost = raw_len + L2_SLOT_OVERHEAD_BYTES;
    assert_eq!(tile_cost, 256);
    let capacity_tiles = 20usize;
    let cfg = TileCacheConfig::new((tile_cost * capacity_tiles) as u32, 64).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);

    let init_ids: Vec<u64> = (1..=20).collect();
    let (h0, p0, puts0) = drive_synthetic_frame(&mut srv, &mut cli, &init_ids, raw_len, false);
    assert_eq!(h0, 0);
    assert_eq!(p0, 20);
    assert!(puts0.iter().all(|p| !p.admit_main));
    assert_eq!(srv.small_slots(), 20);
    assert_eq!(srv.main_slots(), 0);
    assert_eq!(srv.ghost_len(), 0);

    let (h_ev, p_ev, _) = drive_synthetic_frame(&mut srv, &mut cli, &[21, 22], raw_len, false);
    assert_eq!(h_ev, 0);
    assert_eq!(p_ev, 2);
    assert_eq!(srv.ghost_len(), 2);

    let (h1, p1, puts1) = drive_synthetic_frame(&mut srv, &mut cli, &[1, 2], raw_len, false);
    assert_eq!(h1, 0);
    assert_eq!(p1, 2);
    assert!(
        puts1.iter().all(|p| p.admit_main),
        "Ghost hits must admit directly into Main: {puts1:?}"
    );
    assert_eq!(srv.main_slots(), 2);

    // Warm an 8-tile working set into Main and stream 40 one-hit scan tiles
    // (2x total cache capacity). S3-FIFO keeps 8/8 while equivalent LRU hits 0/8.
    let working_set: Vec<u64> = (100..108).collect();
    drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    let (warm_hits, _, _) = drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    assert_eq!(warm_hits, working_set.len());

    let mut lru: VecDeque<u64> = working_set.iter().copied().collect();
    let lru_access = |lru: &mut VecDeque<u64>, id: u64| -> bool {
        if let Some(pos) = lru.iter().position(|&x| x == id) {
            lru.remove(pos);
            lru.push_back(id);
            true
        } else {
            if lru.len() >= capacity_tiles {
                lru.pop_front();
            }
            lru.push_back(id);
            false
        }
    };
    for chunk in 0..5u64 {
        let scan_ids: Vec<u64> = (0..8).map(|i| 1000 + chunk * 8 + i).collect();
        let (sh, _, _) = drive_synthetic_frame(&mut srv, &mut cli, &scan_ids, raw_len, false);
        assert_eq!(sh, 0);
        for &id in &scan_ids {
            assert!(!lru_access(&mut lru, id));
        }
    }
    assert!(srv.main_slots() >= working_set.len());

    let (s3_ret_hits, s3_ret_puts, _) =
        drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    let lru_ret_hits = working_set
        .iter()
        .filter(|&&id| lru_access(&mut lru, id))
        .count();
    assert_eq!(s3_ret_hits, working_set.len());
    assert_eq!(s3_ret_puts, 0);
    assert_eq!(lru_ret_hits, 0);
}

#[test]
fn test_s3fifo_widened_slot_id_over_1024_and_lazy_growth() {
    // 1. Lazy growth: default `256 MiB` L1 + `256 MiB` L2 must not eagerly
    //    allocate full slot tables or L1 buffers.
    let mut srv_def = ServerTileCache::new();
    let mut cli_def = ClientTileCache::new();
    assert_eq!(srv_def.l2_table_len(), 0);
    assert_eq!(cli_def.l2_table_len(), 0);
    assert_eq!(cli_def.l1_capacity_bytes(), 0);

    let raw_len = 128usize;
    drive_synthetic_frame(&mut srv_def, &mut cli_def, &[1, 2, 3], raw_len, false);
    assert!(srv_def.l2_table_len() <= 8);
    assert!(cli_def.l2_table_len() <= 8);
    assert_eq!(cli_def.l1_occupied_slots(), 0);
    assert_eq!(cli_def.l1_used_bytes(), 0);
    assert_eq!(cli_def.l1_capacity_bytes(), 0);
    assert_eq!(cli_def.used_bytes(), 3 * 256);

    // 2. Widened `slot_id > 1024`: populate 1,600 live compressed slots and
    //    verify 21-bit `CacheHitRef` roundtrip and exact lockstep.
    if !cfg!(miri) {
        let cfg = TileCacheConfig::new(2 * 1024 * 1024, 4096).unwrap();
        let mut srv = ServerTileCache::with_config(cfg);
        let mut cli = ClientTileCache::with_budgets(0, cfg);
        let mut max_slot_id = 0u32;
        for batch in 0..16u64 {
            let ids: Vec<u64> = (0..100).map(|i| batch * 100 + i + 1).collect();
            let (hits, puts, put_meta) =
                drive_synthetic_frame(&mut srv, &mut cli, &ids, raw_len, false);
            assert_eq!(hits, 0);
            assert_eq!(puts, 100);
            for p in put_meta {
                max_slot_id = max_slot_id.max(p.slot_id);
            }
        }
        assert!(max_slot_id >= 1599);
        assert_eq!(srv.occupied_slots(), 1600);
        assert_eq!(cli.occupied_slots(), 1600);

        let high_ids: Vec<u64> = (1501..=1600).collect();
        let (high_hits, high_puts, _) =
            drive_synthetic_frame(&mut srv, &mut cli, &high_ids, raw_len, false);
        assert_eq!(high_hits, 100);
        assert_eq!(high_puts, 0);
    }
}

#[test]
fn test_s3fifo_untrusted_wire_rejections() {
    let cfg = TileCacheConfig::new(64 * 1024, 256).unwrap();
    let mut cli = ClientTileCache::with_budgets(64 * 1024, cfg);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };

    // 1. Server announcing a budget or slot limit above client's configured L2 is rejected.
    let oversized_budget = TileCacheConfig::new(128 * 1024, 256).unwrap();
    assert!(cli.apply_header_ops(Some(oversized_budget), &[]).is_err());
    let oversized_slots = TileCacheConfig::new(64 * 1024, 512).unwrap();
    assert!(cli.apply_header_ops(Some(oversized_slots), &[]).is_err());

    // Populate valid slot 0 (16x16, XRGB / has_alpha = false).
    let put0 = FramePut {
        put: CachePut::small(0),
        rect,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    cli.commit_frame_s3fifo(&[], vec![Some(put0)], false)
        .unwrap();

    let hit_full = |slot_id: u32| {
        CacheHitRef {
            slot_id,
            region: CacheHitRegion::Full,
        }
        .to_u24()
        .unwrap()
            + 1
    };

    // 2. Hit on empty/evicted slot returns Err.
    let empty_hit = [AtomicU32::new(hit_full(1))];
    assert!(
        cli.prepare_step2_hits(&empty_hit, &[rect], &[], false)
            .is_err()
    );
    assert!(cli.validate_puts_only_hits(&empty_hit).is_err());

    // 3. Hit with out-of-range slot_id returns Err.
    let oob_hit = [AtomicU32::new(hit_full(cfg.slot_id_limit() as u32 + 5))];
    assert!(
        cli.prepare_step2_hits(&oob_hit, &[rect], &[], false)
            .is_err()
    );

    // 4. Format (`has_alpha`) mismatch returns Err.
    let alpha_mismatch = [AtomicU32::new(hit_full(0))];
    assert!(
        cli.prepare_step2_hits(&alpha_mismatch, &[rect], &[], true)
            .is_err()
    );

    // 5. Dimension mismatch returns Err.
    let bad_rect = TileRect {
        x: 0,
        y: 0,
        w: 32,
        h: 16,
    };
    assert!(
        cli.prepare_step2_hits(&alpha_mismatch, &[bad_rect], &[], false)
            .is_err()
    );

    // 6. Duplicate `CachePut` slot_id in same frame returns Err and cleans pending state.
    let dup_puts = vec![
        Some(FramePut {
            put: CachePut::small(2),
            rect,
            payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
        }),
        Some(FramePut {
            put: CachePut::small(2),
            rect,
            payload: TilePayload::Leaf(LeafPayload::Solid([7, 8, 9, 0xFF])),
        }),
    ];
    assert!(cli.install_pending_puts(&dup_puts).is_err());
    assert_eq!(cli.l2_slot_state(2), None);

    // 7. `CachePut` overwriting an occupied slot returns Err.
    let overwrite_puts = vec![Some(FramePut {
        put: CachePut::small(0),
        rect,
        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
    })];
    assert!(cli.install_pending_puts(&overwrite_puts).is_err());

    // 8. `CachePut` with out-of-range slot_id returns Err.
    let oob_puts = vec![Some(FramePut {
        put: CachePut::small(cfg.slot_id_limit() as u32),
        rect,
        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
    })];
    assert!(cli.install_pending_puts(&oob_puts).is_err());

    // 9. `commit_frame_s3fifo` targeting an occupied slot returns Err.
    let bad_commit = vec![Some(FramePut {
        put: CachePut::small(0),
        rect,
        payload: TilePayload::Leaf(LeafPayload::Solid([9, 9, 9, 0xFF])),
    })];
    assert!(cli.commit_frame_s3fifo(&[], bad_commit, false).is_err());
}

#[test]
fn test_client_l1_lazy_promotion_pinning_rollback_and_recycling() {
    let tile_w = 16u32;
    let tile_h = 16u32;
    let tile_bytes = (tile_w * tile_h * 4) as usize; // 1024 B
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tile_w,
        h: tile_h,
    };
    let cfg = TileCacheConfig::new(64 * 1024, 64).unwrap();
    // L1 fits exactly 2 tiles (2048 B).
    let mut cli = ClientTileCache::with_budgets(tile_bytes * 2, cfg);

    // Admit 3 tiles into L2; cold `CachePut` must NOT allocate any L1 memory.
    let puts: Vec<Option<FramePut>> = (0..3u32)
        .map(|slot_id| {
            Some(FramePut {
                put: CachePut::small(slot_id),
                rect,
                payload: make_synthetic_payload(u64::from(slot_id) + 1, 64),
            })
        })
        .collect();
    cli.commit_frame_s3fifo(&[], puts, false).unwrap();
    assert_eq!(cli.occupied_slots(), 3);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);

    let hit_ref = |slot_id: u32| {
        CacheHitRef {
            slot_id,
            region: CacheHitRegion::Full,
        }
        .to_u24()
        .unwrap()
            + 1
    };

    // Frame 1: hit slot 0 twice (same slot -> 1 promote + 1 deferred) and slot 1 once.
    let hits_f1 = [
        AtomicU32::new(hit_ref(0)),
        AtomicU32::new(hit_ref(0)),
        AtomicU32::new(hit_ref(1)),
    ];
    let plan1 = cli
        .prepare_step2_hits(&hits_f1, &[rect, rect, rect], &[], false)
        .unwrap();
    assert!(plan1.l1_ready_hits.is_empty());
    assert_eq!(plan1.l1_promote_jobs.len(), 2);
    assert_eq!(plan1.deferred_same_slot_hits.len(), 1);
    assert!(plan1.direct_l2_hits.is_empty());

    // Execute Step-2 promotions via `SyncL1Slots` + RAII `ClaimedL1Slot`.
    {
        let (sync_l1, l2_slots, _) = cli.step2_views();
        for (worker_idx, &job) in plan1.l1_promote_jobs.iter().enumerate() {
            assert!(matches!(
                l2_slots[job.l2_slot as usize],
                L2Slot::Occupied(_)
            ));
            // SAFETY: `prepare_step2_hits` assigned disjoint `l1_idx` per promote job.
            let mut claimed = unsafe { sync_l1.claim_l1_slot(worker_idx, job) };
            let fill = Vec4u8(job.l2_slot as u8, 0x22, 0x33, 0xFF);
            {
                let mut view = claimed.pixels_spare_view_mut();
                for ry in 0..view.height() {
                    view.row_mut(ry).fill(MaybeUninit::new(fill));
                }
            }
            // SAFETY: Every pixel in `0..slot_w * slot_h` was initialized above.
            let pixels = unsafe { claimed.commit() };
            assert_eq!(pixels.len(), (tile_w * tile_h) as usize);
            assert_eq!(pixels[0], fill);
        }
        // Deferred same-slot hit reads the newly-promoted L1 buffer.
        // SAFETY: All `plan1.l1_promote_jobs` were committed above so the L1 slot is initialized and immutable.
        let (src_px, stride) = unsafe { sync_l1.hit_src(plan1.deferred_same_slot_hits[0]) };
        assert_eq!(stride, tile_w as usize);
        assert_eq!(src_px[0], Vec4u8(0, 0x22, 0x33, 0xFF));
    }
    cli.finalize_step2_promotions(&plan1.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 2);
    assert_eq!(cli.l1_used_bytes(), tile_bytes * 2);
    assert!(cli.l2_slot_state(0).unwrap().2);
    assert!(cli.l2_slot_state(1).unwrap().2);
    assert!(!cli.l2_slot_state(2).unwrap().2);

    // Frame 2: hit slots 0, 1 (both warm L1 -> pinned!) AND slot 2 (L2 miss).
    // Because slots 0 and 1 are pinned for Frame 2, slot 2 MUST NOT evict them
    // and falls back cleanly to `direct_l2_hits`.
    let hits_f2 = [
        AtomicU32::new(hit_ref(0)),
        AtomicU32::new(hit_ref(1)),
        AtomicU32::new(hit_ref(2)),
    ];
    let plan2 = cli
        .prepare_step2_hits(&hits_f2, &[rect, rect, rect], &[], false)
        .unwrap();
    assert_eq!(plan2.l1_ready_hits.len(), 2);
    assert!(plan2.l1_promote_jobs.is_empty());
    assert_eq!(plan2.direct_l2_hits.len(), 1);
    assert!(matches!(
        plan2.direct_l2_hits[0].source,
        L2HitSource::Occupied(2)
    ));

    // Frame 3: hit slot 2 alone -> evicts LRU tail (slot 0), reserves L1 for
    // slot 2, then drops `ClaimedL1Slot` WITHOUT `commit()` to test RAII rollback.
    let hits_f3 = [AtomicU32::new(hit_ref(2))];
    let plan3 = cli
        .prepare_step2_hits(&hits_f3, &[rect], &[], false)
        .unwrap();
    assert_eq!(plan3.l1_promote_jobs.len(), 1);
    {
        let (sync_l1, _, _) = cli.step2_views();
        // SAFETY: Single-threaded test claims `plan3.l1_promote_jobs[0]` uniquely for worker 0.
        let claimed = unsafe { sync_l1.claim_l1_slot(0, plan3.l1_promote_jobs[0]) };
        drop(claimed);
    }
    cli.finalize_step2_promotions(&plan3.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), tile_bytes);
    assert!(!cli.l2_slot_state(2).unwrap().2);

    // `256 KiB` (`TILE_PIXELS`) buffer recycling across `reset_in_band` resyncs
    // and full release via `clear_and_trim()`.
    let full_rect = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let full_bytes = TILE_PIXELS * 4;
    let mut cli_256k = ClientTileCache::with_budgets(full_bytes * 2, cfg);
    cli_256k
        .commit_frame_s3fifo(
            &[],
            vec![Some(FramePut {
                put: CachePut::small(0),
                rect: full_rect,
                payload: make_synthetic_payload(1, 64),
            })],
            false,
        )
        .unwrap();
    let hit_256k = [AtomicU32::new(hit_ref(0))];
    let p_256k = cli_256k
        .prepare_step2_hits(&hit_256k, &[full_rect], &[], false)
        .unwrap();
    {
        let (sync_l1, _, _) = cli_256k.step2_views();
        // SAFETY: Single-threaded test claims `p_256k.l1_promote_jobs[0]` uniquely for worker 0.
        let mut claimed = unsafe { sync_l1.claim_l1_slot(0, p_256k.l1_promote_jobs[0]) };
        {
            let mut view = claimed.pixels_spare_view_mut();
            for ry in 0..view.height() {
                view.row_mut(ry)
                    .fill(MaybeUninit::new(Vec4u8(7, 8, 9, 0xFF)));
            }
        }
        // SAFETY: Every pixel in `claimed.pixels_spare_view_mut()` was initialized above.
        unsafe { claimed.commit() };
    }
    cli_256k.finalize_step2_promotions(&p_256k.l1_promote_jobs);
    let (ptr_before, cap_before) = cli_256k.l1_slot_buf_info(0).unwrap();
    assert_eq!(cap_before, TILE_PIXELS);

    // Active resync keeps the 256 KiB buffer in the worker recycle shard.
    cli_256k.reset_in_band(cfg).unwrap();
    assert_eq!(cli_256k.l1_occupied_slots(), 0);
    assert_eq!(cli_256k.l1_capacity_bytes(), full_bytes);

    // Re-admitting and promoting reuses the exact recycled 256 KiB allocation.
    cli_256k
        .commit_frame_s3fifo(
            &[],
            vec![Some(FramePut {
                put: CachePut::small(0),
                rect: full_rect,
                payload: make_synthetic_payload(2, 64),
            })],
            false,
        )
        .unwrap();
    let p_256k_2 = cli_256k
        .prepare_step2_hits(&hit_256k, &[full_rect], &[], false)
        .unwrap();
    {
        let (sync_l1, _, _) = cli_256k.step2_views();
        // SAFETY: Single-threaded test claims `p_256k_2.l1_promote_jobs[0]` uniquely for worker 0.
        let mut claimed = unsafe { sync_l1.claim_l1_slot(0, p_256k_2.l1_promote_jobs[0]) };
        {
            let mut view = claimed.pixels_spare_view_mut();
            for ry in 0..view.height() {
                view.row_mut(ry)
                    .fill(MaybeUninit::new(Vec4u8(1, 2, 3, 0xFF)));
            }
        }
        // SAFETY: Every pixel in `claimed.pixels_spare_view_mut()` was initialized above.
        unsafe { claimed.commit() };
    }
    cli_256k.finalize_step2_promotions(&p_256k_2.l1_promote_jobs);
    let (ptr_after, _) = cli_256k.l1_slot_buf_info(0).unwrap();
    assert_eq!(ptr_after, ptr_before);

    cli_256k.clear_and_trim();
    assert_eq!(cli_256k.occupied_slots(), 0);
    assert_eq!(cli_256k.l1_occupied_slots(), 0);
    assert_eq!(cli_256k.l1_capacity_bytes(), 0);
}

#[test]
fn test_flat_server_slot_compactness_and_metadata_hygiene() {
    assert_eq!(std::mem::size_of::<ServerSlot>(), 32);
    assert_eq!(std::mem::size_of::<GhostSlot>(), 32);

    let mut srv = ServerTileCache::new();
    assert_eq!(srv.metadata_bytes(), 0);
    assert_eq!(srv.l2_table_len(), 0);
    assert_eq!(srv.sub_hashes_len(), 0);
    assert_eq!(srv.ghost_arena_len(), 0);
    assert_eq!(srv.index_len(), 0);

    let tiny_cfg = TileCacheConfig::new(512, 2).unwrap();
    let mut srv_edge = ServerTileCache::with_config(tiny_cfg);
    let mut cli_edge = ClientTileCache::with_budgets(0, tiny_cfg);
    let strip_wide = TileRect {
        x: 0,
        y: 0,
        w: TILE_PIXELS as u32,
        h: 1,
    };
    let strip_tall = TileRect {
        x: 0,
        y: 0,
        w: 1,
        h: TILE_PIXELS as u32,
    };
    let tile_1x1 = TileRect {
        x: 0,
        y: 0,
        w: 1,
        h: 1,
    };
    let run_strip = |srv: &mut ServerTileCache,
                     cli: &mut ClientTileCache,
                     items: &[(TileRect, u64)]|
     -> Vec<TileCacheAction> {
        let entries: Vec<BaseScanEntry> = items
            .iter()
            .enumerate()
            .map(|(i, &(rect, _))| BaseScanEntry::Strip1D { rect, slot_idx: i })
            .collect();
        let scans: Vec<TileHashResult> = items.iter().map(|&(_, id)| make_scan(id)).collect();
        let plan = srv.plan_frame(&entries, None, &scans, false, CompressionMode::Lossless);
        let n = plan.tile_rects.len();
        let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();
        for (idx, &act) in plan.actions.iter().enumerate() {
            match act {
                TileCacheAction::Hit(hr) => {
                    hit_refs[idx].store(hr.to_u24().unwrap() + 1, Ordering::Relaxed);
                },
                TileCacheAction::Put(put) => {
                    let payload = make_synthetic_payload(idx as u64 + 1, 128);
                    put_results[idx].store(
                        pack_put_result(payload.l2_cached_bytes(), 0),
                        Ordering::Relaxed,
                    );
                    frame_puts[idx] = Some(FramePut {
                        put,
                        rect: plan.tile_rects[idx],
                        payload,
                    });
                },
                TileCacheAction::Solid(_) | TileCacheAction::Uncached => {},
            }
        }
        srv.commit_frame(&plan, &put_results, false, CompressionMode::Lossless);
        cli.commit_frame_s3fifo(&hit_refs, frame_puts, false)
            .unwrap();
        assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
        plan.actions
    };

    let acts0 = run_strip(
        &mut srv_edge,
        &mut cli_edge,
        &[(strip_wide, 42), (strip_tall, 42)],
    );
    assert!(matches!(acts0[0], TileCacheAction::Put(p) if !p.admit_main));
    assert!(matches!(acts0[1], TileCacheAction::Put(p) if !p.admit_main));
    let acts1 = run_strip(&mut srv_edge, &mut cli_edge, &[(tile_1x1, 42)]);
    assert!(matches!(acts1[0], TileCacheAction::Put(p) if !p.admit_main));
    assert_eq!(srv_edge.ghost_len(), 1);
    let acts2 = run_strip(
        &mut srv_edge,
        &mut cli_edge,
        &[(strip_tall, 42), (strip_wide, 42)],
    );
    assert!(matches!(acts2[0], TileCacheAction::Hit(_)));
    assert!(matches!(acts2[1], TileCacheAction::Put(p) if p.admit_main));

    assert!(srv_edge.metadata_bytes() > 0);
    srv_edge.reconfigure(TileCacheConfig::DISABLED);
    assert_eq!(srv_edge.metadata_bytes(), 0);
    assert_eq!(srv_edge.l2_table_len(), 0);
    assert_eq!(srv_edge.sub_hashes_len(), 0);
    assert_eq!(srv_edge.ghost_arena_len(), 0);
    assert_eq!(srv_edge.index_len(), 0);

    if !cfg!(miri) {
        let big_cfg = TileCacheConfig::new(16 * 1024 * 1024, 4096).unwrap();
        let mut srv_big = ServerTileCache::with_config(big_cfg);
        let mut cli_big = ClientTileCache::with_budgets(0, big_cfg);
        for batch in 0..25u64 {
            let ids: Vec<u64> = (0..100).map(|i| batch * 100 + i + 1).collect();
            drive_synthetic_frame(&mut srv_big, &mut cli_big, &ids, 128, false);
        }
        assert!(srv_big.l2_table_len() > 2048);
        assert!(srv_big.metadata_bytes() > 0);
        srv_big.clear();
        assert_eq!(srv_big.metadata_bytes(), 0);
        assert_eq!(srv_big.l2_table_len(), 0);
        assert_eq!(srv_big.sub_hashes_len(), 0);
        assert_eq!(srv_big.ghost_arena_len(), 0);
        assert_eq!(srv_big.index_len(), 0);
    }

    srv.clear();
    assert_eq!(srv.metadata_bytes(), 0);
}

#[test]
fn test_flat_sub_hashes_freelist_recycling_and_ghost_ring_churn() {
    let seed = 0x1234_5678_9ABC_DEF0u64;
    let gkey = |id: u64| GhostKey {
        hash: make_hash(id),
        w: 256,
        h: 256,
        has_alpha: false,
    };
    let mut g0 = GhostDir::new();
    g0.insert(seed, gkey(1), 0, None);
    assert_eq!(g0.len(), 0);

    let mut g1 = GhostDir::new();
    g1.insert(seed, gkey(1), 1, None);
    g1.insert(seed, gkey(1), 1, None);
    assert!(g1.contains(seed, &gkey(1)));
    g1.insert(seed, gkey(2), 1, None);
    assert!(!g1.contains(seed, &gkey(1)));
    assert!(g1.contains(seed, &gkey(2)));
    assert_eq!(g1.slots.len(), 1);
    g1.remove(seed, &gkey(2), None);
    assert!(g1.is_empty());
    g1.insert(seed, gkey(3), 1, None);
    assert!(g1.contains(seed, &gkey(3)));
    assert_eq!(g1.slots.len(), 1);

    let mut g3 = GhostDir::new();
    for id in 1..=3 {
        g3.insert(seed, gkey(id), 3, None);
    }
    g3.insert(seed, gkey(1), 3, None);
    g3.remove(seed, &gkey(3), None);
    assert_eq!(g3.len(), 2);
    g3.insert(seed, gkey(4), 3, None);
    assert!(g3.contains(seed, &gkey(2)));
    g3.insert(seed, gkey(5), 3, None);
    assert!(!g3.contains(seed, &gkey(2)));
    assert!(g3.contains(seed, &gkey(1)));
    assert!(g3.contains(seed, &gkey(4)));
    assert!(g3.contains(seed, &gkey(5)));
    assert_eq!(g3.slots.len(), 3);

    let raw_len = 384usize;
    let max_slots = if cfg!(miri) { 16u32 } else { 64u32 };
    let rounds = if cfg!(miri) { 20u64 } else { 250u64 };
    let batch_len = if cfg!(miri) { 6u64 } else { 20u64 };
    let cfg = TileCacheConfig::new(max_slots * 512, max_slots).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);

    let mut next_id = 1u64;
    let mut ghost_admissions = 0usize;
    for round in 0..rounds {
        let mut batch = Vec::with_capacity(batch_len as usize);
        for j in 0..batch_len {
            let base_id = if round >= 5 && j < 2 {
                (round - 4) * batch_len * 4 + j * 4 + 1
            } else {
                let id = next_id;
                next_id += 4;
                id
            };
            batch.push((
                TileRect {
                    x: (j as u32) * 256,
                    y: 0,
                    w: 256,
                    h: 256,
                },
                [base_id, base_id + 1, base_id + 2, base_id + 3],
                0u8,
            ));
        }
        let (acts, _) = drive_tile2d_frame(
            &mut srv,
            &mut cli,
            &batch,
            raw_len,
            false,
            CompressionMode::Lossless,
        );
        for a in acts {
            if matches!(a, TileCacheAction::Put(p) if p.admit_main) {
                ghost_admissions += 1;
            }
        }
        assert!(srv.sub_hashes_len() <= max_slots as usize);
        assert!(srv.ghost_len() <= max_slots as usize);
        assert!(srv.ghost_arena_len() <= max_slots as usize);
    }
    assert!(
        ghost_admissions > 0,
        "Expected ghost re-admissions during splittable churn."
    );
}

#[test]
fn test_flat_server_client_lockstep_subquads_hybrid_cold_fill_and_scale() {
    let cfg_sub = TileCacheConfig::new(4 * 1024 * 1024, 1024).unwrap();
    let mut srv_sub = ServerTileCache::with_config(cfg_sub);
    let mut cli_sub = ClientTileCache::with_budgets(0, cfg_sub);

    let r_200x100 = TileRect {
        x: 0,
        y: 0,
        w: 200,
        h: 100,
    };
    let r_100x200 = TileRect {
        x: 256,
        y: 0,
        w: 100,
        h: 200,
    };
    let r_197x183 = TileRect {
        x: 512,
        y: 0,
        w: 197,
        h: 183,
    };
    let r_256x256 = TileRect {
        x: 768,
        y: 0,
        w: 256,
        h: 256,
    };

    let hybrid_420 = CompressionMode::Hybrid {
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let hybrid_444 = CompressionMode::Hybrid {
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub444,
    };
    let hybrid_q75 = CompressionMode::Hybrid {
        quality: JpegQuality::new(75).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };

    let (acts_init, _) = drive_tile2d_frame(
        &mut srv_sub,
        &mut cli_sub,
        &[
            (r_200x100, [10, 11, 0, 0], PROMOTE_ALL),
            (r_100x200, [20, 21, 0, 0], PROMOTE_ALL),
            (r_197x183, [30, 31, 32, 33], PROMOTE_ALL),
            (
                r_256x256,
                [40, 41, 42, 43],
                PROMOTE_TOP_LEFT | PROMOTE_BOTTOM_RIGHT,
            ),
        ],
        256,
        false,
        hybrid_420,
    );
    let slot_id = |act: TileCacheAction| match act {
        TileCacheAction::Put(p) => p.slot_id,
        other => panic!("Expected Put, got {other:?}."),
    };
    let slot_200x100 = slot_id(acts_init[0]);
    let slot_100x200 = slot_id(acts_init[1]);
    let slot_197x183 = slot_id(acts_init[2]);
    let slot_256x256 = slot_id(acts_init[3]);

    assert_eq!(
        srv_sub.lookup_lossless(make_hash(10), 128, 100, false),
        Some(CacheHitRef {
            slot_id: slot_200x100,
            region: CacheHitRegion::TopLeft,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(11), 72, 100, false),
        Some(CacheHitRef {
            slot_id: slot_200x100,
            region: CacheHitRegion::TopRight,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(11), 128, 100, false),
        None
    );

    assert_eq!(
        srv_sub.lookup_lossless(make_hash(20), 100, 128, false),
        Some(CacheHitRef {
            slot_id: slot_100x200,
            region: CacheHitRegion::TopLeft,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(21), 100, 72, false),
        Some(CacheHitRef {
            slot_id: slot_100x200,
            region: CacheHitRegion::BottomLeft,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(21), 100, 128, false),
        None
    );

    assert_eq!(
        srv_sub.lookup_lossless(make_hash(30), 128, 128, false),
        Some(CacheHitRef {
            slot_id: slot_197x183,
            region: CacheHitRegion::TopLeft,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(31), 69, 128, false),
        Some(CacheHitRef {
            slot_id: slot_197x183,
            region: CacheHitRegion::TopRight,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(32), 128, 55, false),
        Some(CacheHitRef {
            slot_id: slot_197x183,
            region: CacheHitRegion::BottomLeft,
        })
    );
    assert_eq!(
        srv_sub.lookup_lossless(make_hash(33), 69, 55, false),
        Some(CacheHitRef {
            slot_id: slot_197x183,
            region: CacheHitRegion::BottomRight,
        })
    );

    assert_eq!(
        srv_sub.lookup(make_hash(40), 128, 128, false, CompressionMode::Lossless),
        Some(CacheHitRef {
            slot_id: slot_256x256,
            region: CacheHitRegion::TopLeft,
        })
    );
    assert_eq!(
        srv_sub.lookup(make_hash(43), 128, 128, false, CompressionMode::Lossless),
        Some(CacheHitRef {
            slot_id: slot_256x256,
            region: CacheHitRegion::BottomRight,
        })
    );
    // TR (41) and BL (42) stayed Lossy(85, Sub420): miss in Lossless and any
    // higher-quality/chroma step-up (`Hybrid(85, 444)` or `Hybrid(90, 420)`),
    // and hit on exact (`Hybrid(85, 420)`) or lower-quality step-down (`Hybrid(75, 420)`).
    let hybrid_q90_420 = CompressionMode::Hybrid {
        quality: JpegQuality::new(90).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    for &(id, exp_reg) in &[
        (41u64, CacheHitRegion::TopRight),
        (42u64, CacheHitRegion::BottomLeft),
    ] {
        assert_eq!(
            srv_sub.lookup(make_hash(id), 128, 128, false, CompressionMode::Lossless),
            None
        );
        assert_eq!(
            srv_sub.lookup(make_hash(id), 128, 128, false, hybrid_444),
            None
        );
        assert_eq!(
            srv_sub.lookup(make_hash(id), 128, 128, false, hybrid_q90_420),
            None
        );
        assert_eq!(
            srv_sub.lookup(make_hash(id), 128, 128, false, hybrid_q75),
            Some(CacheHitRef {
                slot_id: slot_256x256,
                region: exp_reg,
            })
        );
        assert_eq!(
            srv_sub.lookup(make_hash(id), 128, 128, false, hybrid_420),
            Some(CacheHitRef {
                slot_id: slot_256x256,
                region: exp_reg,
            })
        );
    }

    for &(mode, promo) in &[
        (CompressionMode::Lossless, 0u8),
        (hybrid_420, PROMOTE_TOP_LEFT | PROMOTE_BOTTOM_RIGHT),
    ] {
        let mut srv_cf = ServerTileCache::with_config(cfg_sub);
        assert!(srv_cf.is_cold());
        let mut dedup = srv_cf.take_cold_fill_dedup(4);
        let sq = ColdSubQuads {
            hashes: [
                make_hash(500),
                make_hash(501),
                make_hash(502),
                make_hash(503),
            ],
            metas: [RectScanMeta::UNKNOWN; 4],
            n_quads: 4,
        };
        let p_hash = make_hash(599);
        let q_rect = TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        };
        let initial_q = TileQuality::initial_for_mode(mode);
        let a0 = dedup.claim_tile(r_256x256, p_hash, Some(sq), false, initial_q);
        let a1 = dedup.claim_tile(r_256x256, p_hash, Some(sq), false, initial_q);
        let a2 = dedup.claim_tile(q_rect, make_hash(501), None, false, initial_q);
        let put0 = match a0 {
            TileCacheAction::Put(p) => p,
            other => panic!("Expected Put, got {other:?}."),
        };
        assert_eq!(
            a1,
            TileCacheAction::Hit(CacheHitRef {
                slot_id: put0.slot_id,
                region: CacheHitRegion::Full,
            })
        );
        assert_eq!(
            a2,
            TileCacheAction::Hit(CacheHitRef {
                slot_id: put0.slot_id,
                region: CacheHitRegion::TopRight,
            })
        );
        assert_eq!(dedup.allocated_slots(), 1);
        let tile_rects = [r_256x256, r_256x256, q_rect];
        let outcomes = [
            ColdTileOutcome::Put {
                put: put0,
                hash: p_hash,
                sub_quads: Some(sq),
                l2_bytes: 512,
                promo_mask: promo,
                dict_id: 0,
            },
            ColdTileOutcome::Hit(put0.slot_id),
            ColdTileOutcome::Hit(put0.slot_id),
        ];
        srv_cf.commit_cold_fill(dedup, &tile_rects, &outcomes, false, mode);
        assert_eq!(srv_cf.occupied_slots(), 1);
        assert_eq!(srv_cf.used_bytes(), 512);
        assert_eq!(srv_cf.l2_slot_states(), vec![(put0.slot_id, 2, 512)]);
        assert_eq!(
            srv_cf.lookup(p_hash, 256, 256, false, mode),
            Some(CacheHitRef {
                slot_id: put0.slot_id,
                region: CacheHitRegion::Full,
            })
        );
        assert_eq!(
            srv_cf.lookup(make_hash(500), 128, 128, false, CompressionMode::Lossless),
            Some(CacheHitRef {
                slot_id: put0.slot_id,
                region: CacheHitRegion::TopLeft,
            })
        );
    }

    let mut srv_abort = ServerTileCache::with_config(cfg_sub);
    let mut dedup_ab = srv_abort.take_cold_fill_dedup(2);
    let _ = dedup_ab.claim_tile(
        r_256x256,
        make_hash(777),
        None,
        false,
        TileQuality::Lossless,
    );
    srv_abort.abort_cold_fill(dedup_ab);
    assert!(srv_abort.is_cold());
    assert_eq!(srv_abort.occupied_slots(), 0);
    assert_eq!(srv_abort.index_len(), 0);
    assert_eq!(srv_abort.take_reset_pending(), Some(cfg_sub));

    if !cfg!(miri) {
        let cfg_10k = TileCacheConfig::new(64 * 1024 * 1024, 10_000).unwrap();
        let mut srv_10k = ServerTileCache::with_config(cfg_10k);
        let mut cli_10k = ClientTileCache::with_budgets(0, cfg_10k);
        let shapes = [
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 112,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 112,
                h: 256,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
        ];

        let mut id = 10_000u64;
        for batch_idx in 0..105u64 {
            let mut batch = Vec::with_capacity(100);
            for j in 0..100usize {
                let s = shapes[(batch_idx as usize + j) % shapes.len()];
                let rect = TileRect {
                    x: (j as u32) * 256,
                    y: 0,
                    w: s.w,
                    h: s.h,
                };
                batch.push((rect, [id, id + 1, id + 2, id + 3], 0u8));
                id += 4;
            }
            drive_tile2d_frame(
                &mut srv_10k,
                &mut cli_10k,
                &batch,
                128,
                false,
                CompressionMode::Lossless,
            );
        }
        assert_eq!(srv_10k.occupied_slots(), 10_000);
        assert_eq!(cli_10k.occupied_slots(), 10_000);
        assert_eq!(srv_10k.ghost_len(), 500);
        assert!(
            srv_10k.metadata_bytes() < 3 * 1024 * 1024,
            "10k-slot flat directory should stay compact (< 3 MiB), got {} B.",
            srv_10k.metadata_bytes()
        );

        let mut hit_batch = Vec::with_capacity(100);
        let last_start = id - 400;
        for j in 0..100usize {
            let s = shapes[(104 + j) % shapes.len()];
            let tid = last_start + (j as u64) * 4;
            hit_batch.push((
                TileRect {
                    x: (j as u32) * 256,
                    y: 0,
                    w: s.w,
                    h: s.h,
                },
                [tid, tid + 1, tid + 2, tid + 3],
                0u8,
            ));
        }
        let (hit_acts, _) = drive_tile2d_frame(
            &mut srv_10k,
            &mut cli_10k,
            &hit_batch,
            128,
            false,
            CompressionMode::Lossless,
        );
        assert_eq!(hit_acts.len(), 100);
        assert!(
            hit_acts
                .iter()
                .all(|a| matches!(a, TileCacheAction::Hit(_)))
        );

        srv_10k.clear();
        assert_eq!(srv_10k.metadata_bytes(), 0);
        assert_eq!(srv_10k.index_len(), 0);
        assert_eq!(srv_10k.occupied_slots(), 0);
    }
}

#[test]
fn test_plan_frame_admission_bypass_preserves_hits_and_blocks_churn() {
    let cfg = TileCacheConfig::new(4096, 8).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);

    // Seed 2 cached tiles (one 256x256 splittable, one 128x128 non-splittable)
    // in `Small` (`freq = 0`).
    let r0 = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let r1 = TileRect {
        x: 256,
        y: 0,
        w: 128,
        h: 128,
    };
    let (seed_acts, _) = drive_tile2d_frame(
        &mut srv,
        &mut cli,
        &[(r0, [10, 11, 12, 13], 0), (r1, [20, 0, 0, 0], 0)],
        512,
        false,
        CompressionMode::Lossless,
    );
    assert!(matches!(seed_acts[0], TileCacheAction::Put(_)));
    assert!(matches!(seed_acts[1], TileCacheAction::Put(_)));
    let occ_before = srv.occupied_slots();
    let bytes_before = srv.used_bytes();
    let ghost_before = srv.ghost_len();

    // Plan a mixed frame with `allow_admit = false`:
    // - tile 0: inter-frame parent Hit (r0)
    // - tile 1: inter-frame sub-quadrant Hit (quad 1 of r0)
    // - tile 2: Solid tile
    // - tile 3: Miss (must emit Uncached, not Put!)
    // - tile 4: Duplicate of tile 3 (must ALSO emit Uncached, not intra-frame Hit!)
    let mut entries = Vec::new();
    let mut scans = Vec::new();
    // Tile 0: r0 parent hit
    for q in 0..4usize {
        scans.push(TileHashResult {
            hash: make_hash(10 + q as u64),
            meta: RectScanMeta::UNKNOWN,
        });
    }
    entries.push(BaseScanEntry::Tile2D {
        rect: r0,
        quad_slots: [0, 1, 2, 3],
        n_quads: 4,
    });
    // Tile 1: quad 1 of r0 (`128x128` sub-quadrant hit)
    scans.push(TileHashResult {
        hash: make_hash(11),
        meta: RectScanMeta::UNKNOWN,
    });
    entries.push(BaseScanEntry::Tile2D {
        rect: r1,
        quad_slots: [4, 0, 0, 0],
        n_quads: 1,
    });
    // Tile 2: solid 128x128
    scans.push(TileHashResult {
        hash: [0u8; 16],
        meta: RectScanMeta {
            solid_px: Some([1, 2, 3, 255]),
            all_opaque: true,
        },
    });
    entries.push(BaseScanEntry::Tile2D {
        rect: TileRect {
            x: 384,
            y: 0,
            w: 128,
            h: 128,
        },
        quad_slots: [5, 0, 0, 0],
        n_quads: 1,
    });
    // Tile 3 & Tile 4: identical uncached misses (256x256)
    for t in 0..2u32 {
        let base = scans.len();
        for q in 0..4usize {
            scans.push(TileHashResult {
                hash: make_hash(900 + q as u64),
                meta: RectScanMeta::UNKNOWN,
            });
        }
        entries.push(BaseScanEntry::Tile2D {
            rect: TileRect {
                x: 0,
                y: (t + 1) * 256,
                w: 256,
                h: 256,
            },
            quad_slots: [base, base + 1, base + 2, base + 3],
            n_quads: 4,
        });
    }

    let plan = srv.plan_frame_with_admission(
        &entries,
        None,
        &scans,
        false,
        CompressionMode::Lossless,
        false,
    );
    assert!(plan.planned_puts.is_empty());
    assert_eq!(plan.actions.len(), 5);
    assert!(matches!(
        plan.actions[0],
        TileCacheAction::Hit(CacheHitRef {
            region: CacheHitRegion::Full,
            ..
        })
    ));
    assert!(matches!(
        plan.actions[1],
        TileCacheAction::Hit(CacheHitRef {
            region: CacheHitRegion::TopRight,
            ..
        })
    ));
    assert_eq!(plan.actions[2], TileCacheAction::Solid([1, 2, 3, 255]));
    assert_eq!(plan.actions[3], TileCacheAction::Uncached);
    assert_eq!(plan.actions[4], TileCacheAction::Uncached);

    // Commit both sides in lockstep: inter-frame hits still bump `freq`
    // while occupied slots, bytes, and ghost entries stay completely flat.
    srv.commit_frame(&plan, &[], false, CompressionMode::Lossless);
    let hit_refs: Vec<AtomicU32> = plan
        .actions
        .iter()
        .map(|a| match *a {
            TileCacheAction::Hit(hr) => AtomicU32::new(hr.to_u24().unwrap() + 1),
            _ => AtomicU32::new(0),
        })
        .collect();
    cli.commit_frame_s3fifo(&hit_refs, Vec::new(), false)
        .unwrap();

    assert_eq!(srv.occupied_slots(), occ_before);
    assert_eq!(srv.used_bytes(), bytes_before);
    assert_eq!(srv.ghost_len(), ghost_before);
    assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
    let slot0_bytes = cli.l2_slot_state(0).unwrap().1;
    let slot1_bytes = cli.l2_slot_state(1).unwrap().1;
    // Slot 0 received 2 inter-frame hits (parent + TopRight quad) -> freq == 2.
    assert_eq!(cli.l2_slot_state(0), Some((2, slot0_bytes, false)));
    // Slot 1 untouched -> freq == 0.
    assert_eq!(cli.l2_slot_state(1), Some((0, slot1_bytes, false)));
}

fn drive_mode_frame(
    srv: &mut ServerTileCache,
    cli: &mut ClientTileCache,
    tile_ids: &[u64],
    mode: CompressionMode,
    promo_mask: u8,
) -> Vec<TileCacheAction> {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    let entries: Vec<BaseScanEntry> = (0..tile_ids.len())
        .map(|i| BaseScanEntry::Strip1D { rect, slot_idx: i })
        .collect();
    let scans: Vec<TileHashResult> = tile_ids
        .iter()
        .map(|&id| TileHashResult {
            hash: make_hash(id),
            meta: RectScanMeta::UNKNOWN,
        })
        .collect();

    let plan = srv.plan_frame(&entries, None, &scans, false, mode);
    if let Some(reset) = plan.reset_tile_cache {
        cli.apply_header_ops(Some(reset), &[]).unwrap();
    }
    let n = plan.tile_rects.len();
    let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();

    for (tile_idx, &action) in plan.actions.iter().enumerate() {
        match action {
            TileCacheAction::Hit(hit_ref) => {
                hit_refs[tile_idx].store(hit_ref.to_u24().unwrap() + 1, Ordering::Relaxed);
            },
            TileCacheAction::Put(put) => {
                let payload = make_synthetic_payload(tile_ids[tile_idx], 128);
                let l2_bytes = payload.l2_cached_bytes();
                put_results[tile_idx]
                    .store(pack_put_result(l2_bytes, promo_mask), Ordering::Relaxed);
                frame_puts[tile_idx] = Some(FramePut {
                    put,
                    rect: plan.tile_rects[tile_idx],
                    payload,
                });
            },
            TileCacheAction::Uncached | TileCacheAction::Solid(_) => {},
        }
    }

    let actions = plan.actions.clone();
    srv.commit_frame(&plan, &put_results, false, mode);
    cli.commit_frame_s3fifo(&hit_refs, frame_puts, false)
        .unwrap();
    assert_eq!(srv.occupied_slots(), cli.occupied_slots());
    assert_eq!(srv.used_bytes(), cli.used_bytes());
    assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
    actions
}

#[test]
fn test_lossy_higher_quality_reuse_stepdown_miss_on_stepup_and_lossless_isolation() {
    let cfg = TileCacheConfig::new(64 * 1024, 64).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);

    let q90_444 = CompressionMode::Hybrid {
        quality: JpegQuality::new(90).unwrap(),
        subsamp: JpegSubsamp::Sub444,
    };
    let q85_420 = CompressionMode::Hybrid {
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let q70_420 = CompressionMode::Hybrid {
        quality: JpegQuality::new(70).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let q90_420 = CompressionMode::Hybrid {
        quality: JpegQuality::new(90).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let q85_444 = CompressionMode::Hybrid {
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub444,
    };

    // 1. Insert tile 1 at Q90 4:4:4.
    let acts = drive_mode_frame(&mut srv, &mut cli, &[1], q90_444, 0);
    let TileCacheAction::Put(q90_put) = acts[0] else {
        panic!("Expected initial Put, got {:?}", acts[0]);
    };

    // Stepping down to Q85 4:2:0, Q70 4:2:0, Q90 4:2:0, and Q85 4:4:4 all hit
    // the higher-quality Q90 4:4:4 slot without re-encoding.
    for lower_mode in [q85_420, q70_420, q90_420, q85_444] {
        let acts = drive_mode_frame(&mut srv, &mut cli, &[1], lower_mode, 0);
        assert_eq!(
            acts[0],
            TileCacheAction::Hit(CacheHitRef {
                slot_id: q90_put.slot_id,
                region: CacheHitRegion::Full,
            }),
            "Q90 4:4:4 must satisfy {lower_mode:?}"
        );
    }

    // Strict Lossless isolation: Lossless MUST miss the Lossy Q90 4:4:4 slot.
    let acts = drive_mode_frame(&mut srv, &mut cli, &[1], CompressionMode::Lossless, 0);
    let TileCacheAction::Put(lossless_put) = acts[0] else {
        panic!("Lossless must miss Lossy slot, got {:?}", acts[0]);
    };
    assert_ne!(lossless_put.slot_id, q90_put.slot_id);

    // Once Lossless is cached, Hybrid prefers the Lossless slot.
    let acts = drive_mode_frame(&mut srv, &mut cli, &[1], q70_420, 0);
    assert_eq!(
        acts[0],
        TileCacheAction::Hit(CacheHitRef {
            slot_id: lossless_put.slot_id,
            region: CacheHitRegion::Full,
        })
    );

    // 2. Insert tile 2 at Q70 4:2:0. Stepping UP to Q85 4:2:0 or Q90 4:4:4 MUST
    //    miss so sharp refresh encodes a fresh sharper tile.
    let acts = drive_mode_frame(&mut srv, &mut cli, &[2], q70_420, 0);
    let TileCacheAction::Put(q70_put) = acts[0] else {
        panic!("Expected Put for tile 2 at Q70 4:2:0, got {:?}", acts[0]);
    };
    assert_eq!(
        srv.slot_hit_lossy_mask(
            CacheHitRef {
                slot_id: q70_put.slot_id,
                region: CacheHitRegion::Full,
            },
            q90_444,
        ),
        Some(LOSSY_MASK_FULL),
        "Q70 4:2:0 slot must report degraded relative to Tier-0 Q90 4:4:4"
    );

    let acts_up_85 = drive_mode_frame(&mut srv, &mut cli, &[2], q85_420, 0);
    let TileCacheAction::Put(q85_put) = acts_up_85[0] else {
        panic!(
            "Q70 4:2:0 must NOT satisfy Q85 4:2:0, got {:?}",
            acts_up_85[0]
        );
    };
    assert_ne!(q85_put.slot_id, q70_put.slot_id);

    let acts_up_90 = drive_mode_frame(&mut srv, &mut cli, &[2], q90_444, 0);
    let TileCacheAction::Put(q90_t2_put) = acts_up_90[0] else {
        panic!(
            "Q85 4:2:0 must NOT satisfy Q90 4:4:4, got {:?}",
            acts_up_90[0]
        );
    };
    assert_eq!(
        srv.slot_hit_lossy_mask(
            CacheHitRef {
                slot_id: q90_t2_put.slot_id,
                region: CacheHitRegion::Full,
            },
            q90_444,
        ),
        Some(0),
        "Tier-0 Q90 4:4:4 slot must report sharp (0)"
    );

    // With Q70 4:2:0, Q85 4:2:0, and Q90 4:4:4 all live in the index for tile 2,
    // a stepped-down Q70 4:2:0 lookup MUST prefer the highest-quality Q90 4:4:4 slot.
    let acts_best = drive_mode_frame(&mut srv, &mut cli, &[2], q70_420, 0);
    assert_eq!(
        acts_best[0],
        TileCacheAction::Hit(CacheHitRef {
            slot_id: q90_t2_put.slot_id,
            region: CacheHitRegion::Full,
        }),
        "Stepped-down lookup must prefer the highest-quality cached Lossy slot"
    );

    // 3. Incomparable chroma/quality pairs MUST miss:
    //    Q90 4:2:0 cannot satisfy Q90 4:4:4 (lower chroma);
    //    Q85 4:4:4 cannot satisfy Q90 4:2:0 (lower quality).
    let acts = drive_mode_frame(&mut srv, &mut cli, &[3], q90_420, 0);
    assert!(matches!(acts[0], TileCacheAction::Put(_)));
    let acts = drive_mode_frame(&mut srv, &mut cli, &[3], q90_444, 0);
    assert!(
        matches!(acts[0], TileCacheAction::Put(_)),
        "Q90 4:2:0 must not satisfy Q90 4:4:4"
    );

    let acts = drive_mode_frame(&mut srv, &mut cli, &[4], q85_444, 0);
    assert!(matches!(acts[0], TileCacheAction::Put(_)));
    let acts = drive_mode_frame(&mut srv, &mut cli, &[4], q90_420, 0);
    assert!(
        matches!(acts[0], TileCacheAction::Put(_)),
        "Q85 4:4:4 must not satisfy Q90 4:2:0"
    );
}

#[test]
fn test_lossy_slot_hit_lossy_mask_for_degraded_split_tile() {
    let cfg = TileCacheConfig::new(64 * 1024, 64).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let entries = [BaseScanEntry::Tile2D {
        rect,
        quad_slots: [0, 1, 2, 3],
        n_quads: 4,
    }];
    let scans = [
        TileHashResult {
            hash: make_hash(10),
            meta: RectScanMeta::UNKNOWN,
        },
        TileHashResult {
            hash: make_hash(11),
            meta: RectScanMeta::UNKNOWN,
        },
        TileHashResult {
            hash: make_hash(12),
            meta: RectScanMeta::UNKNOWN,
        },
        TileHashResult {
            hash: make_hash(13),
            meta: RectScanMeta::UNKNOWN,
        },
    ];
    let q85_420 = CompressionMode::Hybrid {
        quality: JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let q90_444 = CompressionMode::Hybrid {
        quality: JpegQuality::new(90).unwrap(),
        subsamp: JpegSubsamp::Sub444,
    };
    let plan = srv.plan_frame(&entries, None, &scans, false, q85_420);
    let TileCacheAction::Put(put) = plan.actions[0] else {
        panic!("Expected Put for splittable tile");
    };
    // Simulate a Split tile where TopLeft & TopRight are lossless and
    // BottomLeft & BottomRight are degraded Q85 4:2:0 JPEG.
    let put_results = [AtomicU64::new(pack_put_result(
        512,
        PROMOTE_TOP_LEFT | PROMOTE_TOP_RIGHT,
    ))];
    srv.commit_frame(&plan, &put_results, false, q85_420);

    assert_eq!(
        srv.slot_hit_lossy_mask(
            CacheHitRef {
                slot_id: put.slot_id,
                region: CacheHitRegion::Full,
            },
            q90_444,
        ),
        Some(LOSSY_MASK_SPLIT | LOSSY_MASK_BOTTOM_LEFT | LOSSY_MASK_BOTTOM_RIGHT),
        "Split hit must report only its JPEG quadrants as degraded"
    );
    assert_eq!(
        srv.slot_hit_lossy_mask(
            CacheHitRef {
                slot_id: put.slot_id,
                region: CacheHitRegion::TopLeft,
            },
            q90_444,
        ),
        Some(0),
        "Lossless sub-quadrant must report sharp"
    );
    assert_eq!(
        srv.slot_hit_lossy_mask(
            CacheHitRef {
                slot_id: put.slot_id,
                region: CacheHitRegion::BottomRight,
            },
            q90_444,
        ),
        Some(LOSSY_MASK_FULL),
        "Degraded JPEG sub-quadrant must report degraded"
    );
}

#[test]
fn test_guillotine_split_masks_miri_safe() {
    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let solid = |b| LeafPayload::Solid([b, b, b, 0xFF]);
    let fake_jpeg = || LeafPayload::Jpeg {
        quality: JpegQuality::new(85).unwrap(),
        data: vec![0xFF, 0xD8, 0xFF, 0xD9],
        alpha: AlphaChannel::Omitted,
    };

    // 1. Single `128x128` guillotine Split (lossless + JPEG vs all-lossless).
    let r128 = tr(0, 0, 128, 128);
    let split_128_mixed = TilePayload::Split(vec![
        SubTile {
            rect: tr(0, 0, 128, 48),
            payload: solid(10),
        },
        SubTile {
            rect: tr(0, 48, 128, 80),
            payload: fake_jpeg(),
        },
    ]);
    assert_eq!(payload_lossy_mask(r128, &split_128_mixed), LOSSY_MASK_FULL);
    assert_eq!(payload_lossless_promotion_mask(r128, &split_128_mixed), 0);

    let split_128_lossless = TilePayload::Split(vec![
        SubTile {
            rect: tr(0, 0, 128, 48),
            payload: solid(10),
        },
        SubTile {
            rect: tr(0, 48, 128, 80),
            payload: solid(20),
        },
    ]);
    assert_eq!(payload_lossy_mask(r128, &split_128_lossless), 0);
    assert_eq!(
        payload_lossless_promotion_mask(r128, &split_128_lossless),
        PROMOTE_ALL
    );

    // 2. Multi-quadrant `256x256` 6-subtile Split:
    //    - TL: whole lossless
    //    - TR: guillotine (lossless + JPEG) -> MUST be marked lossy and NOT promoted!
    //    - BL: whole JPEG -> lossy, NOT promoted
    //    - BR: guillotine (lossless + lossless) -> NOT lossy, promoted!
    let r256 = tr(0, 0, 256, 256);
    let split_256 = TilePayload::Split(vec![
        SubTile {
            rect: tr(0, 0, 128, 128),
            payload: solid(1),
        },
        SubTile {
            rect: tr(128, 0, 48, 128),
            payload: solid(2),
        },
        SubTile {
            rect: tr(176, 0, 80, 128),
            payload: fake_jpeg(),
        },
        SubTile {
            rect: tr(0, 128, 128, 128),
            payload: fake_jpeg(),
        },
        SubTile {
            rect: tr(128, 128, 128, 40),
            payload: solid(3),
        },
        SubTile {
            rect: tr(128, 168, 128, 88),
            payload: solid(4),
        },
    ]);
    assert_eq!(
        payload_lossy_mask(r256, &split_256),
        LOSSY_MASK_SPLIT | LOSSY_MASK_TOP_RIGHT | LOSSY_MASK_BOTTOM_LEFT
    );
    assert_eq!(
        payload_lossless_promotion_mask(r256, &split_256),
        PROMOTE_TOP_LEFT | PROMOTE_BOTTOM_RIGHT
    );
}

#[test]
#[cfg(feature = "decode")]
#[cfg_attr(miri, ignore)]
fn test_guillotine_direct_l2_quad_hit() {
    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let solid = |b| LeafPayload::Solid([b, b, b, 0xFF]);
    let r256 = tr(0, 0, 256, 256);
    let r128 = tr(0, 0, 128, 128);

    // Direct L2 (`L1 = 0`) quadrant hit against a guillotine-split quadrant
    // inside a cached `256x256` 5-subtile Split decodes pixel-exact directly
    // into `dst` without touching sibling quadrants.
    let cfg = TileCacheConfig {
        l2_budget_bytes: 1024 * 1024,
        max_slots: 64,
    };
    let mut client = ClientTileCache::with_budgets(0, cfg);
    let mut decomp = crate::sharding_compression::ShardingDecompressor::new(
        std::num::NonZeroUsize::new(1).unwrap(),
    )
    .unwrap();

    let put_payload = TilePayload::Split(vec![
        SubTile {
            rect: tr(0, 0, 128, 128),
            payload: solid(11),
        },
        SubTile {
            rect: tr(128, 0, 48, 128),
            payload: solid(22),
        },
        SubTile {
            rect: tr(176, 0, 80, 128),
            payload: solid(33),
        },
        SubTile {
            rect: tr(0, 128, 128, 128),
            payload: solid(44),
        },
        SubTile {
            rect: tr(128, 128, 128, 128),
            payload: solid(55),
        },
    ]);
    let decode_stream = |decomp: &mut crate::sharding_compression::ShardingDecompressor,
                         cli: &mut ClientTileCache,
                         meta: crate::format::BufferMetadata,
                         reset: Option<TileCacheConfig>,
                         tile_rects: Vec<TileRect>,
                         tiles: Vec<crate::format::CompressedTile>,
                         out: &mut [u8]| {
        let (tx, rx) = crossbeam_channel::unbounded();
        for t in tiles {
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let stream = crate::format::CompressedTileStream {
            header: crate::format::RawBufferHeader {
                frame_seq: 0,
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: reset,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects,
            },
            tiles: rx,
        };
        let validated = crate::filtering::ValidatedTileStream::new(stream).unwrap();
        crate::filtering::decompress_and_unfilter_streaming(validated, decomp, out, Some(cli))
            .unwrap();
    };

    let meta_256 = crate::format::BufferMetadata {
        width: 256,
        height: 256,
        stride: 256 * 4,
        format: crate::format::BufferFormat::Xrgb8888,
    };
    let mut out1 = vec![0u8; 256 * 256 * 4];
    decode_stream(
        &mut decomp,
        &mut client,
        meta_256,
        Some(cfg),
        vec![r256],
        vec![crate::format::CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut {
                slot_id: 0,
                admit_main: false,
            }),
            payload: put_payload,
        }],
        &mut out1,
    );

    // Frame 2: `128x128` surface hits `TopRight` (guillotine-split `[48px=22 | 80px=33]`)
    // directly from L2 (`L1 = 0`).
    let meta_128 = crate::format::BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: crate::format::BufferFormat::Xrgb8888,
    };
    let mut out2 = vec![0xAAu8; 128 * 128 * 4];
    decode_stream(
        &mut decomp,
        &mut client,
        meta_128,
        None,
        vec![r128],
        vec![crate::format::CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 0,
                region: CacheHitRegion::TopRight,
            }),
        }],
        &mut out2,
    );
    for ry in 0..128usize {
        for rx in 0..128usize {
            let off = (ry * 128 + rx) * 4;
            let exp = if rx < 48 { 22u8 } else { 33u8 };
            assert_eq!(
                &out2[off..off + 4],
                &[exp, exp, exp, 0xFF],
                "direct L2 guillotine quad hit mismatch at ({rx}, {ry})"
            );
        }
    }
}

#[test]
fn test_client_l1_ewma_thrash_guard_bypass_and_recovery() {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
    };
    let tile_bytes = (rect.w * rect.h * 4) as usize;
    let n = L1_THRASH_MIN_ELIGIBLE_HITS;
    let cfg = TileCacheConfig::new(64 * 1024, 128).unwrap();
    // L1 fits exactly one frame (`n` tiles); toggling two disjoint frames thrashes.
    let mut cli = ClientTileCache::with_budgets(tile_bytes * n, cfg);
    let puts: Vec<Option<FramePut>> = (0..(2 * n) as u32)
        .map(|slot_id| {
            Some(FramePut {
                put: CachePut::small(slot_id),
                rect,
                payload: make_synthetic_payload(u64::from(slot_id) + 1, 16),
            })
        })
        .collect();
    cli.commit_frame_s3fifo(&[], puts, false).unwrap();

    let run_tab = |cli: &mut ClientTileCache, start: u32| -> usize {
        let rects = vec![rect; n];
        let hits: Vec<AtomicU32> = (start..start + n as u32)
            .map(|slot_id| {
                AtomicU32::new(
                    CacheHitRef {
                        slot_id,
                        region: CacheHitRegion::Full,
                    }
                    .to_u24()
                    .unwrap()
                        + 1,
                )
            })
            .collect();
        let plan = cli.prepare_step2_hits(&hits, &rects, &[], false).unwrap();
        let promoted = plan.l1_promote_jobs.len();
        {
            let (sync_l1, _, _) = cli.step2_views();
            for (w, &job) in plan.l1_promote_jobs.iter().enumerate() {
                // SAFETY: disjoint `l1_idx` per promote job from `prepare_step2_hits`.
                let mut claimed = unsafe { sync_l1.claim_l1_slot(w, job) };
                {
                    let mut view = claimed.pixels_spare_view_mut();
                    for ry in 0..view.height() {
                        view.row_mut(ry)
                            .fill(MaybeUninit::new(Vec4u8(1, 2, 3, 255)));
                    }
                }
                // SAFETY: every pixel in `rect` was initialized above.
                let _ = unsafe { claimed.commit() };
            }
        }
        cli.finalize_step2_promotions(&plan.l1_promote_jobs);
        promoted
    };

    // 6 consecutive 0%-hit alternating frames decay EWMA 256 -> 45 (< 51),
    // arming bypass for the next `L1_THRASH_BYPASS_FRAMES` frames.
    for i in 0..6 {
        let start = if i % 2 == 0 { 0 } else { n as u32 };
        assert_eq!(
            run_tab(&mut cli, start),
            n,
            "frame {i} should still promote"
        );
    }
    for i in 0..L1_THRASH_BYPASS_FRAMES {
        let start = if i % 2 == 0 { 0 } else { n as u32 };
        assert_eq!(
            run_tab(&mut cli, start),
            0,
            "bypass frame {i} must skip L1 promote"
        );
    }
    // After bypass window expires, probe frame promotes again (and hitting the
    // same tab twice keeps L1 active instead of re-entering bypass).
    let last_start = if L1_THRASH_BYPASS_FRAMES.is_multiple_of(2) {
        0
    } else {
        n as u32
    };
    let _ = run_tab(&mut cli, last_start);
    assert_eq!(run_tab(&mut cli, last_start), 0);
    assert_eq!(cli.l1_bypass_remaining, 0);
    assert!(cli.l1_ewma_hit_q8 >= 128);
}

fn make_band_dict_payload(dict_id: u32, color_len: usize) -> TilePayload {
    TilePayload::Leaf(LeafPayload::BandRepRow {
        dict_id,
        is_rep: vec![0u8; 4],
        fallback_bg: None,
        color: EncodedBytes::Uncompressed(vec![0x33u8; color_len]),
        alpha: AlphaChannel::Omitted,
    })
}

fn make_synthetic_band_dict_meta() -> BandDictMeta {
    BandDictMeta {
        dict_bg: [0x20, 0x20, 0x20],
        dict_pad_h: 16,
    }
}

fn make_synthetic_band_dict_raw(tag: u8) -> Vec<u8> {
    let mut raw = vec![0u8; BAND_DICT_MIN_RAW_BYTES];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = tag.wrapping_add((i % 251) as u8);
    }
    raw
}

fn run_wal_rollback_sequence(
    seed: u64,
    max_slots: u32,
    l2_budget_bytes: u32,
    frame_count: usize,
    rollback_target_idx: usize,
    with_band_dict: bool,
) {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let cfg = TileCacheConfig::new(l2_budget_bytes, max_slots).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);
    let client = 1;
    let surf = 1;

    let mut dict_id = 0u32;
    let mut dict_ops = Vec::new();
    if with_band_dict {
        dict_id = srv
            .band_dicts_mut()
            .define_synthetic_for_test(
                client,
                surf,
                make_synthetic_band_dict_meta(),
                make_synthetic_band_dict_raw((seed & 0xFF) as u8),
                &mut dict_ops,
            )
            .unwrap();
    }

    assert_eq!(srv.state_digest(), 0);
    assert_eq!(cli.state_digest(), 0);
    assert_eq!(srv.recompute_xor_digest(), 0);
    assert_eq!(cli.recompute_xor_digest(), 0);

    let mut snapshots = Vec::with_capacity(frame_count + 1);
    snapshots.push(srv.snapshot_for_test());

    let modes = [
        CompressionMode::Lossless,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        },
        CompressionMode::Hybrid {
            quality: JpegQuality::new(90).unwrap(),
            subsamp: JpegSubsamp::Sub444,
        },
    ];

    for frame_idx in 1..=frame_count {
        let mode = modes[(next_u64() as usize) % modes.len()];
        let has_alpha = (next_u64() & 1) == 0;
        let tile_count = 1 + ((next_u64() as usize) % 6);
        let mut entries = Vec::with_capacity(tile_count);
        let mut scans = Vec::new();

        for t in 0..tile_count {
            let kind = next_u64() % 3;
            let pick_id = |r: &mut dyn FnMut() -> u64| -> u64 {
                if r().is_multiple_of(4) {
                    // Novel unique hash to push evictions and ghost churn.
                    1000 + (frame_idx as u64) * 32 + (r() % 32)
                } else {
                    // Small working set to exercise hits, intra-frame dedup, and ghost re-admits.
                    1 + (r() % 14)
                }
            };
            match kind {
                0 => {
                    // 256x256 splittable Tile2D with 4 sub-quads.
                    let rect = TileRect {
                        x: (t as u32) * 256,
                        y: 0,
                        w: 256,
                        h: 256,
                    };
                    let mut quad_slots = [0usize; 4];
                    for slot in &mut quad_slots {
                        *slot = scans.len();
                        let qid = pick_id(&mut next_u64);
                        scans.push(make_scan(qid));
                    }
                    entries.push(BaseScanEntry::Tile2D {
                        rect,
                        quad_slots,
                        n_quads: 4,
                    });
                },
                1 => {
                    // 128x128 unsplittable Tile2D (can hit sub-quads of 256x256 slots!).
                    let rect = TileRect {
                        x: (t as u32) * 128,
                        y: 0,
                        w: 128,
                        h: 128,
                    };
                    let id = pick_id(&mut next_u64);
                    let slot = scans.len();
                    scans.push(make_scan(id));
                    entries.push(BaseScanEntry::Tile2D {
                        rect,
                        quad_slots: [slot, 0, 0, 0],
                        n_quads: 1,
                    });
                },
                _ => {
                    let rect = TileRect {
                        x: (t as u32) * 64,
                        y: 0,
                        w: 64,
                        h: 64,
                    };
                    let id = pick_id(&mut next_u64);
                    let slot = scans.len();
                    scans.push(make_scan(id));
                    entries.push(BaseScanEntry::Strip1D {
                        rect,
                        slot_idx: slot,
                    });
                },
            }
        }

        let frame_dict_ops = if frame_idx == 1 {
            std::mem::take(&mut dict_ops)
        } else {
            Vec::new()
        };
        let has_dict_ops = !frame_dict_ops.is_empty();

        let plan = srv.plan_frame(&entries, None, &scans, has_alpha, mode);
        if plan.reset_tile_cache.is_some() || has_dict_ops {
            cli.apply_header_ops(plan.reset_tile_cache, &frame_dict_ops)
                .unwrap();
        }

        let n = plan.tile_rects.len();
        let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();

        for (tile_idx, &action) in plan.actions.iter().enumerate() {
            match action {
                TileCacheAction::Hit(hit_ref) => {
                    hit_refs[tile_idx].store(hit_ref.to_u24().unwrap() + 1, Ordering::Relaxed);
                },
                TileCacheAction::Put(put) => {
                    let oversized = next_u64().is_multiple_of(11);
                    let use_dict = dict_id != 0 && !oversized && next_u64().is_multiple_of(3);
                    let payload = if oversized {
                        make_synthetic_payload(
                            (tile_idx as u64) + 1,
                            (l2_budget_bytes as usize) + 64,
                        )
                    } else if use_dict {
                        let color_len = 64 + ((next_u64() as usize) % 256);
                        make_band_dict_payload(dict_id, color_len)
                    } else {
                        let raw_len = 64 + ((next_u64() as usize) % 320);
                        make_synthetic_payload((frame_idx as u64) * 16 + (tile_idx as u64), raw_len)
                    };
                    let l2_bytes = payload.l2_cached_bytes();
                    let promo_mask = if matches!(mode, CompressionMode::Hybrid { .. }) {
                        (next_u64() as u8) & PROMOTE_ALL
                    } else {
                        0
                    };
                    let chosen_dict = if use_dict { dict_id } else { 0 };
                    put_results[tile_idx].store(
                        pack_put_result_with_dict(l2_bytes, promo_mask, chosen_dict),
                        Ordering::Relaxed,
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

        srv.commit_frame_with_wal(
            &plan,
            &put_results,
            has_alpha,
            mode,
            frame_idx as u64,
            has_dict_ops,
        );
        cli.commit_frame_s3fifo(&hit_refs, frame_puts, has_alpha)
            .unwrap();

        assert_eq!(srv.occupied_slots(), cli.occupied_slots());
        assert_eq!(srv.used_bytes(), cli.used_bytes());
        assert_eq!(srv.small_slots(), cli.small_slots());
        assert_eq!(srv.main_slots(), cli.main_slots());
        assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
        assert_eq!(
            srv.state_digest(),
            srv.recompute_xor_digest(),
            "server incremental XOR digest diverged at frame {frame_idx}"
        );
        assert_eq!(
            cli.state_digest(),
            cli.recompute_xor_digest(),
            "client incremental XOR digest diverged at frame {frame_idx}"
        );
        assert_eq!(
            srv.state_digest(),
            cli.state_digest(),
            "server/client XOR digest mismatch at frame {frame_idx}"
        );
        assert_eq!(
            srv.expected_digest_at(frame_idx as u64),
            Some(srv.state_digest())
        );

        snapshots.push(srv.snapshot_for_test());
    }

    // Frame 1 carried `reset_tile_cache: Some(cfg)`, so seqs `1..=frame_count`
    // are continuously reachable in the WAL undo ring.
    let target_seq = 1 + (rollback_target_idx % frame_count);
    assert_eq!(
        srv.expected_resume_digest_at(target_seq as u64),
        Some(snapshots[target_seq].state_digest),
    );
    srv.rollback_to_seq(target_seq as u64).unwrap();
    assert_eq!(
        srv.snapshot_for_test(),
        snapshots[target_seq],
        "WAL rollback to seq {target_seq}/{frame_count} was not bit-exact"
    );
    assert_eq!(srv.state_digest(), srv.recompute_xor_digest());

    // Rolling back further to seq 1 must also restore exact frame-1 state.
    if target_seq > 1 {
        srv.rollback_to_seq(1).unwrap();
        assert_eq!(
            srv.snapshot_for_test(),
            snapshots[1],
            "second-stage WAL rollback to seq 1 was not bit-exact"
        );
        assert_eq!(srv.state_digest(), srv.recompute_xor_digest());
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: if cfg!(miri) { 2 } else { 64 },
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn proptest_server_tile_cache_wal_rollback_bit_exact(
        seed in any::<u64>(),
        max_slots in 4u32..=12,
        budget_slots in 2u32..=8,
        frame_count in 2usize..=8,
        rollback_target_idx in 0usize..8,
        with_band_dict in any::<bool>(),
    ) {
        let l2_budget = budget_slots * (256 + L2_SLOT_OVERHEAD_BYTES as u32);
        run_wal_rollback_sequence(
            seed,
            max_slots,
            l2_budget,
            frame_count,
            rollback_target_idx,
            with_band_dict,
        );
    }
}

#[test]
fn test_xor_state_digest_lockstep_puts_hits_promotions_evictions_and_resets() {
    let slot_bytes = 128 + L2_SLOT_OVERHEAD_BYTES;
    // Budget fits exactly 4 slots (10% small = 1 slot, 90% main = 3 slots).
    let cfg = TileCacheConfig::new((slot_bytes * 4) as u32, 4).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);
    let client = 1;
    let surf = 1;

    let assert_lockstep = |srv: &ServerTileCache, cli: &ClientTileCache, step: &str| {
        assert_eq!(
            srv.state_digest(),
            srv.recompute_xor_digest(),
            "server digest mismatch at {step}"
        );
        assert_eq!(
            cli.state_digest(),
            cli.recompute_xor_digest(),
            "client digest mismatch at {step}"
        );
        assert_eq!(
            srv.state_digest(),
            cli.state_digest(),
            "server/client digest mismatch at {step}"
        );
    };

    assert_eq!(srv.state_digest(), 0);
    assert_lockstep(&srv, &cli, "initial");

    // Frame 1: Put tile 1 into Small (with a live BandDict ref).
    let mut ops = Vec::new();
    let dict_id = srv
        .band_dicts_mut()
        .define_synthetic_for_test(
            client,
            surf,
            make_synthetic_band_dict_meta(),
            make_synthetic_band_dict_raw(7),
            &mut ops,
        )
        .unwrap();
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let plan1 = srv.plan_frame(
        &[BaseScanEntry::Strip1D { rect, slot_idx: 0 }],
        None,
        &[make_scan(1)],
        false,
        CompressionMode::Lossless,
    );
    cli.apply_header_ops(plan1.reset_tile_cache, &ops).unwrap();
    let TileCacheAction::Put(put1) = plan1.actions[0] else {
        panic!("expected Put for tile 1");
    };
    let p1 = make_band_dict_payload(dict_id, 64);
    let p1_bytes = p1.l2_cached_bytes();
    srv.commit_frame_with_wal(
        &plan1,
        &[AtomicU64::new(pack_put_result_with_dict(
            p1_bytes, 0, dict_id,
        ))],
        false,
        CompressionMode::Lossless,
        1,
        true,
    );
    cli.commit_frame_s3fifo(
        &[AtomicU32::new(0)],
        vec![Some(FramePut {
            put: put1,
            rect,
            payload: p1,
        })],
        false,
    )
    .unwrap();
    assert_ne!(srv.state_digest(), 0);
    assert_lockstep(&srv, &cli, "put_with_dict");

    // Frames 2..=5: 4 consecutive hits bump freq 0 -> 1 -> 2 -> 3, then saturate.
    let mut digest_prev = srv.state_digest();
    for hit_num in 1..=4usize {
        let (_, _, _) = drive_synthetic_frame(&mut srv, &mut cli, &[1], 128, false);
        assert_lockstep(&srv, &cli, &format!("hit_{hit_num}"));
        if hit_num <= S3FIFO_MAX_FREQ as usize {
            assert_ne!(
                srv.state_digest(),
                digest_prev,
                "freq bump {hit_num} must change state_digest"
            );
        } else {
            assert_eq!(
                srv.state_digest(),
                digest_prev,
                "saturated freq hit must leave state_digest unchanged"
            );
        }
        digest_prev = srv.state_digest();
    }

    // Drive enough puts to promote tile 1 Small->Main, trigger Main reinsert,
    // evict from Small (ghost) & Main, and re-admit from Ghost into Main.
    let mut seq = srv.committed_seq();
    let snap_before_churn = srv.snapshot_for_test();
    let seq_before_churn = seq;
    for batch in [
        &[2u64, 3][..],
        &[4, 5][..],
        &[2, 6][..],
        &[7, 8][..],
        &[3, 9][..],
    ] {
        seq += 1;
        let entries: Vec<BaseScanEntry> = (0..batch.len())
            .map(|i| BaseScanEntry::Strip1D { rect, slot_idx: i })
            .collect();
        let scans: Vec<TileHashResult> = batch.iter().map(|&id| make_scan(id)).collect();
        let plan = srv.plan_frame(&entries, None, &scans, false, CompressionMode::Lossless);
        let n = plan.tile_rects.len();
        let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();
        for (i, &act) in plan.actions.iter().enumerate() {
            match act {
                TileCacheAction::Hit(h) => {
                    hit_refs[i].store(h.to_u24().unwrap() + 1, Ordering::Relaxed);
                },
                TileCacheAction::Put(put) => {
                    let payload = make_synthetic_payload(batch[i], 128);
                    let l2_bytes = payload.l2_cached_bytes();
                    put_results[i].store(pack_put_result(l2_bytes, 0), Ordering::Relaxed);
                    frame_puts[i] = Some(FramePut { put, rect, payload });
                },
                TileCacheAction::Solid(_) | TileCacheAction::Uncached => {},
            }
        }
        srv.commit_frame_with_wal(
            &plan,
            &put_results,
            false,
            CompressionMode::Lossless,
            seq,
            false,
        );
        cli.commit_frame_s3fifo(&hit_refs, frame_puts, false)
            .unwrap();
        assert_lockstep(&srv, &cli, &format!("churn_seq_{seq}"));
    }

    // Roll back server to `seq_before_churn` and verify digest & full state match.
    srv.rollback_to_seq(seq_before_churn).unwrap();
    assert_eq!(srv.snapshot_for_test(), snap_before_churn);
    assert_eq!(srv.state_digest(), srv.recompute_xor_digest());

    // Reset returns both digests to 0.
    srv.reset_for_peer();
    cli.clear();
    assert_eq!(srv.state_digest(), 0);
    assert_eq!(cli.state_digest(), 0);
    assert_lockstep(&srv, &cli, "post_reset");
}

#[test]
fn test_wal_cold_fill_rollback_barrier_caps_prune_abort_and_retired_dict_restore() {
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    let slot_bytes = 128 + L2_SLOT_OVERHEAD_BYTES;
    let cfg = TileCacheConfig::new((slot_bytes * 4) as u32, 4).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);

    // 1. `ColdFill` rollback (`seq 1 -> seq 0`) and subsequent delta rollback.
    let snap0 = srv.snapshot_for_test();
    let _ = srv.take_reset_pending();
    let mut dedup = srv.take_cold_fill_dedup(2);
    let h1 = make_hash(101);
    let h2 = make_hash(102);
    let p1 = dedup.claim_tile(rect, h1, None, false, TileQuality::Lossless);
    let p2 = dedup.claim_tile(rect, h2, None, false, TileQuality::Lossless);
    let (TileCacheAction::Put(put1), TileCacheAction::Put(put2)) = (p1, p2) else {
        panic!("expected Put for cold fill tiles");
    };
    let outcomes = vec![
        ColdTileOutcome::Put {
            put: put1,
            hash: h1,
            sub_quads: None,
            l2_bytes: slot_bytes,
            promo_mask: 0,
            dict_id: 0,
        },
        ColdTileOutcome::Put {
            put: put2,
            hash: h2,
            sub_quads: None,
            l2_bytes: slot_bytes,
            promo_mask: 0,
            dict_id: 0,
        },
    ];
    srv.commit_cold_fill_with_wal(
        dedup,
        &[rect, rect],
        &outcomes,
        false,
        CompressionMode::Lossless,
        1,
        false,
    );
    let snap1 = srv.snapshot_for_test();
    assert_eq!(srv.wal_frame_count(), 1);
    assert_eq!(srv.expected_resume_digest_at(0), None);
    assert_eq!(srv.expected_resume_digest_at(1), Some(srv.state_digest()));

    // Commit a delta frame at seq 2, then test `abort_planned_frame` on seq 3.
    let plan2 = srv.plan_frame(
        &[BaseScanEntry::Strip1D { rect, slot_idx: 0 }],
        None,
        &[make_scan(103)],
        false,
        CompressionMode::Lossless,
    );
    srv.commit_frame_with_wal(
        &plan2,
        &[AtomicU64::new(pack_put_result(slot_bytes, 0))],
        false,
        CompressionMode::Lossless,
        2,
        false,
    );
    let snap2 = srv.snapshot_for_test();
    assert_eq!(srv.wal_frame_count(), 2);
    assert!(srv.wal_live_bytes() > 0);
    assert!(srv.wal_allocated_bytes() > 0);

    // Plan frame 3 (allocating headroom slot) and abort it -> exact snap2 restored.
    let plan3 = srv.plan_frame(
        &[BaseScanEntry::Strip1D { rect, slot_idx: 0 }],
        None,
        &[make_scan(104)],
        false,
        CompressionMode::Lossless,
    );
    srv.abort_planned_frame(&plan3);
    assert_eq!(srv.snapshot_for_test(), snap2);

    // Roll back `2 -> 1 -> 0` bit-exact across delta AND ColdFill.
    srv.rollback_to_seq(1).unwrap();
    assert_eq!(srv.snapshot_for_test(), snap1);
    srv.rollback_to_seq(0).unwrap();
    assert_eq!(srv.snapshot_for_test(), snap0);
    assert_eq!(srv.state_digest(), 0);

    // 2. Retired `BandDict` last-L2-ref eviction rollback (`restore_l2_ref`) +
    //    `has_dict_ops` barrier keeping `expected_digest_at` intact.
    let client = 1;
    let surf = 1;
    let mut ops1 = Vec::new();
    let d1 = srv
        .band_dicts_mut()
        .define_synthetic_for_test(
            client,
            surf,
            make_synthetic_band_dict_meta(),
            make_synthetic_band_dict_raw(1),
            &mut ops1,
        )
        .unwrap();
    let plan_d1 = srv.plan_frame(
        &[BaseScanEntry::Strip1D { rect, slot_idx: 0 }],
        None,
        &[make_scan(201)],
        false,
        CompressionMode::Lossless,
    );
    srv.commit_frame_with_wal(
        &plan_d1,
        &[AtomicU64::new(pack_put_result_with_dict(slot_bytes, 0, d1))],
        false,
        CompressionMode::Lossless,
        10,
        true,
    );
    let digest_10 = srv.state_digest();
    assert_eq!(srv.band_dicts().l2_refcount(d1), 1);

    // Replace surface's dict -> retires `d1` (still pinned with `l2_refs == 1`).
    let mut ops2 = Vec::new();
    let _d2 = srv
        .band_dicts_mut()
        .define_synthetic_for_test(
            client,
            surf,
            make_synthetic_band_dict_meta(),
            make_synthetic_band_dict_raw(2),
            &mut ops2,
        )
        .unwrap();
    assert!(!ops2.is_empty());
    let plan_d2 = srv.plan_frame(
        &[BaseScanEntry::Strip1D { rect, slot_idx: 0 }],
        None,
        &[make_scan(202)],
        false,
        CompressionMode::Lossless,
    );
    srv.commit_frame_with_wal(
        &plan_d2,
        &[AtomicU64::new(pack_put_result(slot_bytes, 0))],
        false,
        CompressionMode::Lossless,
        11,
        true,
    );
    // Barrier at seq 11 blocks rollback to seq 10, but keeps `expected_digest_at(10)`
    // so an in-flight `FrameAck` for seq 10 still verifies cleanly.
    assert_eq!(srv.expected_resume_digest_at(10), None);
    assert!(srv.rollback_to_seq(10).is_err());
    assert_eq!(srv.expected_digest_at(10), Some(digest_10));
    let snap11 = srv.snapshot_for_test();
    assert_eq!(srv.band_dicts().l2_refcount(d1), 1);

    // Frame 12 evicts tile 201 (the last L2 pin on retired `d1`), removing `d1`
    // from `ServerBandDictTable::entries`.
    let entries_evict: Vec<BaseScanEntry> = (0..4)
        .map(|i| BaseScanEntry::Strip1D { rect, slot_idx: i })
        .collect();
    let scans_evict: Vec<TileHashResult> = (203u64..207).map(make_scan).collect();
    let plan_evict = srv.plan_frame(
        &entries_evict,
        None,
        &scans_evict,
        false,
        CompressionMode::Lossless,
    );
    let pr_evict: Vec<AtomicU64> = (0..plan_evict.tile_rects.len())
        .map(|_| AtomicU64::new(pack_put_result(slot_bytes, 0)))
        .collect();
    srv.commit_frame_with_wal(
        &plan_evict,
        &pr_evict,
        false,
        CompressionMode::Lossless,
        12,
        false,
    );
    assert_eq!(srv.band_dicts().l2_refcount(d1), 0);

    // Roll back `12 -> 11`: `restore_l2_ref(d1)` must re-insert the retired stub
    // entry so `snapshot_for_test()` matches `snap11` bit-for-bit!
    srv.rollback_to_seq(11).unwrap();
    assert_eq!(srv.snapshot_for_test(), snap11);
    assert_eq!(srv.band_dicts().l2_refcount(d1), 1);

    // 3. `prune_wal_through` and WAL op/byte cap overflow fallback.
    for seq in 12u64..=14 {
        let p = srv.plan_frame(
            &[BaseScanEntry::Strip1D { rect, slot_idx: 0 }],
            None,
            &[make_scan(300 + seq)],
            false,
            CompressionMode::Lossless,
        );
        srv.commit_frame_with_wal(
            &p,
            &[AtomicU64::new(pack_put_result(slot_bytes, 0))],
            false,
            CompressionMode::Lossless,
            seq,
            false,
        );
    }
    assert_eq!(srv.wal_frame_count(), 3);
    srv.prune_wal_through(13);
    assert_eq!(srv.wal_frame_count(), 1);
    assert_eq!(srv.expected_resume_digest_at(12), None);
    assert!(srv.expected_resume_digest_at(13).is_some());
    assert!(srv.wal_allocated_bytes() > 0);

    // Tight WAL op cap triggers clean overflow fallback without corrupting state_digest.
    srv.set_wal_limits(16, 1, 64 * 1024);
    let p_over = srv.plan_frame(
        &[
            BaseScanEntry::Strip1D { rect, slot_idx: 0 },
            BaseScanEntry::Strip1D { rect, slot_idx: 1 },
        ],
        None,
        &[make_scan(401), make_scan(402)],
        false,
        CompressionMode::Lossless,
    );
    srv.commit_frame_with_wal(
        &p_over,
        &[
            AtomicU64::new(pack_put_result(slot_bytes, 0)),
            AtomicU64::new(pack_put_result(slot_bytes, 0)),
        ],
        false,
        CompressionMode::Lossless,
        15,
        false,
    );
    assert_eq!(srv.wal_frame_count(), 0);
    assert_eq!(srv.wal_live_bytes(), 0);
    assert_eq!(srv.expected_resume_digest_at(14), None);
    assert_eq!(srv.expected_digest_at(15), Some(srv.state_digest()));
    assert_eq!(srv.state_digest(), srv.recompute_xor_digest());
}

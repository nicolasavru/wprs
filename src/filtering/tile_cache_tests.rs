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

use super::*;
use crate::filtering::tile_hash::TileHashResult;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::TilePayload;

fn q(v: u8) -> JpegQuality {
    JpegQuality::new(v).unwrap()
}

fn make_hash(id: u64) -> TileHash {
    let mut h = [0u8; 16];
    h[..8].copy_from_slice(&id.to_le_bytes());
    h[8..16].copy_from_slice(&id.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
    h
}

fn make_synthetic_payload(id: u64, raw_len: usize) -> TilePayload {
    assert!(raw_len >= 2);
    let mut data = vec![0u8; raw_len - 1];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (id as u8).wrapping_add(i as u8);
    }
    TilePayload::Leaf(LeafPayload::Jpeg {
        quality: JpegQuality::DEFAULT,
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
    let scans: Vec<TileHashResult> = tile_ids
        .iter()
        .map(|&id| TileHashResult {
            hash: make_hash(id),
            meta: RectScanMeta::UNKNOWN,
        })
        .collect();

    let plan = srv.plan_frame(&entries, None, &scans, has_alpha, CompressionMode::Lossless);
    if let Some(reset) = plan.reset_tile_cache {
        cli.apply_header_ops(Some(reset)).unwrap();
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
            TileCacheAction::Uncached | TileCacheAction::Solid(_) => {},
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

#[test]
fn test_s3fifo_scan_resistance_ghost_promotion_and_lru_comparison() {
    // Each synthetic tile costs `128 (L2_SLOT_OVERHEAD_BYTES) + 128 = 256` bytes.
    // Budget = `256 * 20 = 5120` B -> Small = 10% = 512 B (2 tiles), Main = 18 tiles.
    let raw_len = 128usize;
    let tile_cost = raw_len + crate::serialization::framing::L2_SLOT_OVERHEAD_BYTES;
    assert_eq!(tile_cost, 256);
    let capacity_tiles = 20usize;
    let cfg = TileCacheConfig::new((tile_cost * capacity_tiles) as u32, 64).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);

    // 1. Ghost promotion: fill the 20-tile budget (`1..=20`) into Small, then
    //    insert 2 more tiles (`21, 22`) so `1` and `2` evict from Small into
    //    Ghost with `freq == 0`. Re-requesting `1` and `2` must hit Ghost and
    //    emit `CachePut { admit_main: true }`.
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
        "ghost hits must admit directly into Main: {puts1:?}"
    );
    assert_eq!(srv.main_slots(), 2);

    // 2. Scan-resistance vs equivalent-capacity LRU:
    //    Warm a working set `A` of 8 tiles into `Main` (insert + hit once).
    let working_set: Vec<u64> = (100..108).collect();
    drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    // Tiles evicted from Small during the 8-tile burst land in Ghost and
    // promote to Main on the next frame; surviving Small tiles get `freq = 1`
    // and promote to Main on Small eviction.
    drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    let (warm_hits, _, _) = drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    assert_eq!(warm_hits, working_set.len());

    // Stream 40 one-hit scan tiles (2x total cache capacity) in 5 frames of 8.
    // An equivalent 20-slot LRU evicts 100% of `working_set`.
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
    assert!(
        srv.main_slots() >= working_set.len(),
        "hit working-set tiles must promote into Main during scan eviction"
    );

    // Return to `working_set`: S3-FIFO keeps 8/8 (100%) in Main while LRU hits 0/8!
    let (s3_ret_hits, s3_ret_puts, _) =
        drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
    let lru_ret_hits = working_set
        .iter()
        .filter(|&&id| lru_access(&mut lru, id))
        .count();
    assert_eq!(
        s3_ret_hits,
        working_set.len(),
        "S3-FIFO must keep working set across 2x scan"
    );
    assert_eq!(s3_ret_puts, 0);
    assert_eq!(
        lru_ret_hits, 0,
        "equivalent-budget LRU must evict working set under 2x scan"
    );
}

#[test]
fn test_s3fifo_widened_slot_id_over_1024_and_lazy_growth() {
    // 1. Lazy growth: default `256 MiB` L1 + `256 MiB` L2 (`max_slots = 262,144`)
    //    must not eagerly allocate full slot tables or L1 buffers.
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

    // 2. Widened `slot_id > 1024`: populate > 1,024 live compressed slots
    //    and verify 21-bit `CacheHitRef` roundtrip and exact lockstep.
    let cfg = TileCacheConfig::new(2 * 1024 * 1024, 4096).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);
    let mut max_slot_id = 0u32;
    let (n_batches, batch_len, hit_start, total_slots): (u64, u64, u64, usize) = if cfg!(miri) {
        (1, 1025, 1025, 1025)
    } else {
        (16, 100, 1501, 1600)
    };
    let slot_raw_len = if cfg!(miri) { 8usize } else { raw_len };
    for batch in 0..n_batches {
        let ids: Vec<u64> = (0..batch_len).map(|i| batch * batch_len + i + 1).collect();
        let (hits, puts, put_meta) =
            drive_synthetic_frame(&mut srv, &mut cli, &ids, slot_raw_len, false);
        assert_eq!(hits, 0);
        assert_eq!(puts, batch_len as usize);
        for p in put_meta {
            max_slot_id = max_slot_id.max(p.slot_id);
        }
    }
    assert!(
        max_slot_id >= (total_slots - 1) as u32,
        "expected slot_id >= {} (> 10-bit 1023 ceiling), got {max_slot_id}",
        total_slots - 1
    );
    assert_eq!(srv.occupied_slots(), total_slots);
    assert_eq!(cli.occupied_slots(), total_slots);

    // Hit the high-numbered slots (all `slot_id > 1024`).
    let high_ids: Vec<u64> = (hit_start..=total_slots as u64).collect();
    let (high_hits, high_puts, _) =
        drive_synthetic_frame(&mut srv, &mut cli, &high_ids, slot_raw_len, false);
    assert_eq!(high_hits, high_ids.len());
    assert_eq!(high_puts, 0);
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
    assert!(cli.apply_header_ops(Some(oversized_budget)).is_err());
    let oversized_slots = TileCacheConfig::new(64 * 1024, 512).unwrap();
    assert!(cli.apply_header_ops(Some(oversized_slots)).is_err());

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

fn drive_tile2d_frame(
    srv: &mut ServerTileCache,
    cli: &mut ClientTileCache,
    tiles: &[(TileRect, [u64; 4], [Option<[u8; 4]>; 4], u8)],
    raw_payload_bytes: usize,
    has_alpha: bool,
    mode: CompressionMode,
) -> (Vec<TileCacheAction>, Vec<TileRect>) {
    let mut entries = Vec::with_capacity(tiles.len());
    let mut scans = Vec::new();
    for &(rect, qids, qsolids, _) in tiles {
        let (_, n_quads) = tile_quadrants(rect);
        let mut quad_slots = [0usize; 4];
        for q in 0..n_quads {
            quad_slots[q] = scans.len();
            scans.push(TileHashResult {
                hash: make_hash(qids[q]),
                meta: RectScanMeta {
                    solid_px: qsolids[q],
                    all_opaque: !has_alpha,
                },
            });
        }
        entries.push(BaseScanEntry::Tile2D {
            rect,
            quad_slots,
            n_quads,
        });
    }

    let plan = srv.plan_frame(&entries, None, &scans, has_alpha, mode);
    if let Some(reset) = plan.reset_tile_cache {
        cli.apply_header_ops(Some(reset)).unwrap();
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
                    .map_or(0, |t| t.3);
                let payload = make_synthetic_payload(tile_idx as u64 + 1, raw_payload_bytes);
                let l2_bytes = payload.l2_cached_bytes();
                put_results[tile_idx]
                    .store(pack_put_result(l2_bytes, promo_mask), Ordering::Relaxed);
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
    (plan.actions, plan.tile_rects)
}

#[test]
fn test_flat_server_slot_compactness_and_metadata_hygiene() {
    assert_eq!(std::mem::size_of::<ServerSlot>(), 32);
    assert_eq!(std::mem::size_of::<GhostSlot>(), 32);

    // 1. Lazy growth: fresh default cache allocates 0 heap bytes.
    let mut srv = ServerTileCache::new();
    assert_eq!(srv.metadata_bytes(), 0);
    assert_eq!(srv.l2_table_len(), 0);
    assert_eq!(srv.sub_hashes_len(), 0);
    assert_eq!(srv.ghost_arena_len(), 0);
    assert_eq!(srv.index_len(), 0);

    // 2. Max-dimension 65536x1 and 1x65536 Strip1D tiles roundtrip losslessly
    //    through `w_minus_1` / `h_minus_1` in both `ServerSlot` and `GhostSlot`,
    //    and never collide with 1x1 tiles sharing the same hash.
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
        let scans: Vec<TileHashResult> = items
            .iter()
            .map(|&(_, id)| TileHashResult {
                hash: make_hash(id),
                meta: RectScanMeta::UNKNOWN,
            })
            .collect();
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
        plan.actions
    };

    let acts0 = run_strip(
        &mut srv_edge,
        &mut cli_edge,
        &[(strip_wide, 42), (strip_tall, 42)],
    );
    assert!(matches!(acts0[0], TileCacheAction::Put(p) if !p.admit_main));
    assert!(matches!(acts0[1], TileCacheAction::Put(p) if !p.admit_main));
    // Same hash with 1x1 must MISS (evicts `strip_wide` to Ghost) and NOT collide.
    let acts1 = run_strip(&mut srv_edge, &mut cli_edge, &[(tile_1x1, 42)]);
    assert!(matches!(acts1[0], TileCacheAction::Put(p) if !p.admit_main));
    assert_eq!(srv_edge.ghost_len(), 1);
    // Re-requesting `strip_wide` must hit Ghost (`admit_main == true`) while `strip_tall`
    // is still resident in Small!
    let acts2 = run_strip(
        &mut srv_edge,
        &mut cli_edge,
        &[(strip_tall, 42), (strip_wide, 42)],
    );
    assert!(matches!(acts2[0], TileCacheAction::Hit(_)));
    assert!(matches!(acts2[1], TileCacheAction::Put(p) if p.admit_main));

    // 3. `reconfigure(DISABLED)` drops backing memory even on small caches.
    assert!(srv_edge.metadata_bytes() > 0);
    srv_edge.reconfigure(TileCacheConfig::DISABLED);
    assert_eq!(srv_edge.metadata_bytes(), 0);
    assert_eq!(srv_edge.l2_table_len(), 0);
    assert_eq!(srv_edge.sub_hashes_len(), 0);
    assert_eq!(srv_edge.ghost_arena_len(), 0);
    assert_eq!(srv_edge.index_len(), 0);

    // 4. `clear()` drops oversized backing (> 2048 slots) cleanly to 0 bytes.
    let big_cfg = TileCacheConfig::new(16 * 1024 * 1024, 4096).unwrap();
    let mut srv_big = ServerTileCache::with_config(big_cfg);
    if cfg!(miri) {
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };
        let n = 2050usize;
        let entries: Vec<BaseScanEntry> = (0..n)
            .map(|i| BaseScanEntry::Strip1D { rect, slot_idx: i })
            .collect();
        let scans: Vec<TileHashResult> = (1..=n as u64)
            .map(|id| TileHashResult {
                hash: make_hash(id),
                meta: RectScanMeta::UNKNOWN,
            })
            .collect();
        let plan = srv_big.plan_frame(&entries, None, &scans, false, CompressionMode::Lossless);
        let put_results: Vec<AtomicU64> = (0..n)
            .map(|_| AtomicU64::new(pack_put_result(256, 0)))
            .collect();
        srv_big.commit_frame(&plan, &put_results, false, CompressionMode::Lossless);
    } else {
        let mut cli_big = ClientTileCache::with_budgets(0, big_cfg);
        for batch in 0..25u64 {
            let ids: Vec<u64> = (0..100).map(|i| batch * 100 + i + 1).collect();
            drive_synthetic_frame(&mut srv_big, &mut cli_big, &ids, 128, false);
        }
    }
    assert!(srv_big.l2_table_len() > 2048);
    assert!(srv_big.metadata_bytes() > 0);
    srv_big.clear();
    assert_eq!(srv_big.metadata_bytes(), 0);
    assert_eq!(srv_big.l2_table_len(), 0);
    assert_eq!(srv_big.sub_hashes_len(), 0);
    assert_eq!(srv_big.ghost_arena_len(), 0);
    assert_eq!(srv_big.index_len(), 0);

    // Clean check on unused `srv`.
    srv.clear();
    assert_eq!(srv.metadata_bytes(), 0);
}

#[test]
fn test_flat_sub_hashes_freelist_recycling_and_ghost_ring_churn() {
    // 1. Direct `GhostDir` edge-case check (`cap = 0, 1, 2`, duplicate re-insert,
    //    head/middle/tail removal, and wraparound).
    let seed = 0x1234_5678_9ABC_DEF0u64;
    let gkey = |id: u64| GhostKey {
        hash: make_hash(id),
        w: 256,
        h: 256,
        has_alpha: false,
    };
    let mut g0 = GhostDir::new();
    g0.insert(seed, gkey(1), 0);
    assert_eq!(g0.len(), 0);

    let mut g1 = GhostDir::new();
    g1.insert(seed, gkey(1), 1);
    g1.insert(seed, gkey(1), 1);
    assert!(g1.contains(seed, &gkey(1)));
    g1.insert(seed, gkey(2), 1);
    assert!(!g1.contains(seed, &gkey(1)));
    assert!(g1.contains(seed, &gkey(2)));
    assert_eq!(g1.slots.len(), 1);
    g1.remove(seed, &gkey(2));
    assert!(g1.is_empty());
    g1.insert(seed, gkey(3), 1);
    assert!(g1.contains(seed, &gkey(3)));
    assert_eq!(g1.slots.len(), 1);

    let mut g3 = GhostDir::new();
    for id in 1..=3 {
        g3.insert(seed, gkey(id), 3);
    }
    // Re-inserting oldest (`1`) moves it to tail so `2` becomes oldest.
    g3.insert(seed, gkey(1), 3);
    // Removing middle (`3`) frees its slot without evicting `2` or `1`.
    g3.remove(seed, &gkey(3));
    assert_eq!(g3.len(), 2);
    // Inserting `4` fills freed slot (no eviction); inserting `5` evicts `2`.
    g3.insert(seed, gkey(4), 3);
    assert!(g3.contains(seed, &gkey(2)));
    g3.insert(seed, gkey(5), 3);
    assert!(!g3.contains(seed, &gkey(2)));
    assert!(g3.contains(seed, &gkey(1)));
    assert!(g3.contains(seed, &gkey(4)));
    assert!(g3.contains(seed, &gkey(5)));
    assert_eq!(g3.slots.len(), 3);

    // 2. Splittable 256x256 insert/evict cycles with Ghost hits & churn:
    //    `sub_hashes.len()` and `ghost_arena_len()` must stay strictly bounded (`<= max_slots`).
    let raw_len = 384usize; // l2_bytes = 512 B
    let (max_slots, n_rounds, per_round, ghost_stride) = if cfg!(miri) {
        (12u32, 10u64, 4u64, 16u64)
    } else {
        (64u32, 250u64, 20u64, 80u64)
    };
    let cfg = TileCacheConfig::new(max_slots * 512, max_slots).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);
    let mut cli = ClientTileCache::with_budgets(0, cfg);
    let full_256 = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };

    let mut next_id = 1u64;
    let mut ghost_admissions = 0usize;
    for round in 0..n_rounds {
        let mut batch = Vec::with_capacity(per_round as usize);
        for j in 0..per_round {
            // Periodically re-request tiles that were evicted to Ghost to exercise
            // `ghost.remove` + `admit_main` alongside fresh splittable churn.
            let base_id = if round >= 5 && j < 4.min(per_round) {
                (round - 4) * ghost_stride + j * 4 + 1
            } else {
                let id = next_id;
                next_id += 4;
                id
            };
            // Mix 4 non-solid quads, 1 solid quad, and all-4-different-solid-quads tiles.
            let solids = match (round + j) % 7 {
                0 => [Some([10, 20, 30, 255]), None, None, None],
                1 => [
                    Some([1, 0, 0, 255]),
                    Some([2, 0, 0, 255]),
                    Some([3, 0, 0, 255]),
                    Some([4, 0, 0, 255]),
                ],
                _ => [None; 4],
            };
            batch.push((
                TileRect {
                    x: (j as u32) * 256,
                    y: 0,
                    w: full_256.w,
                    h: full_256.h,
                },
                [base_id, base_id + 1, base_id + 2, base_id + 3],
                solids,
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
        assert!(
            srv.sub_hashes_len() <= max_slots as usize,
            "round {round}: sub_hashes leaked ({} > {max_slots})",
            srv.sub_hashes_len()
        );
        assert!(
            srv.ghost_len() <= max_slots as usize,
            "round {round}: ghost_len exceeded cap ({} > {max_slots})",
            srv.ghost_len()
        );
        assert!(
            srv.ghost_arena_len() <= max_slots as usize,
            "round {round}: ghost arena leaked ({} > {max_slots})",
            srv.ghost_arena_len()
        );
    }
    assert!(
        ghost_admissions > 0,
        "expected ghost re-admissions during 5,000-tile churn"
    );
}

#[test]
fn test_flat_server_client_lockstep_10k_subquads_hybrid_and_cold_fill() {
    // 1. Odd/partial edge tile sub-quadrant hits & dimension isolation.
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
        quality: q(85),
        subsamp: JpegSubsamp::Sub420,
    };
    let hybrid_444 = CompressionMode::Hybrid {
        quality: q(85),
        subsamp: JpegSubsamp::Sub444,
    };
    let hybrid_q75 = CompressionMode::Hybrid {
        quality: q(75),
        subsamp: JpegSubsamp::Sub420,
    };

    // Insert 4 distinct splittable shapes; on `r_256x256`, promote ONLY TL + BR to Lossless.
    let (acts_init, _) = drive_tile2d_frame(
        &mut srv_sub,
        &mut cli_sub,
        &[
            (r_200x100, [10, 11, 0, 0], [None; 4], PROMOTE_ALL),
            (r_100x200, [20, 21, 0, 0], [None; 4], PROMOTE_ALL),
            (r_197x183, [30, 31, 32, 33], [None; 4], PROMOTE_ALL),
            (
                r_256x256,
                [40, 41, 42, 43],
                [None; 4],
                PROMOTE_TOP_LEFT | PROMOTE_BOTTOM_RIGHT,
            ),
        ],
        256,
        false,
        hybrid_420,
    );
    let slot_200x100 = match acts_init[0] {
        TileCacheAction::Put(p) => p.slot_id,
        other => panic!("expected Put, got {other:?}"),
    };
    let slot_100x200 = match acts_init[1] {
        TileCacheAction::Put(p) => p.slot_id,
        other => panic!("expected Put, got {other:?}"),
    };
    let slot_197x183 = match acts_init[2] {
        TileCacheAction::Put(p) => p.slot_id,
        other => panic!("expected Put, got {other:?}"),
    };
    let slot_256x256 = match acts_init[3] {
        TileCacheAction::Put(p) => p.slot_id,
        other => panic!("expected Put, got {other:?}"),
    };

    // Verify exact sub-quadrant hits with asymmetric dimensions (`72x100`, `100x72`,
    // `69x128`, `128x55`, `69x55`) AND wrong-dimension non-hits.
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

    // Verify Hybrid lossless/lossy quadrant promotion isolation on `slot_256x256`.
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
        quality: q(90),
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

    // 2. ColdFillDedup reuse (Lossless fast path, Hybrid fallback path, and abort_cold_fill).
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
            other => panic!("expected Put, got {other:?}"),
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

    // Verify `abort_cold_fill` resets cleanly and arms in-band reset.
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

    // 3. Large-scale lockstep equivalence (`ServerTileCache` <-> `ClientTileCache`)
    //    with mixed splittable, edge-partial, and 128x128 tiles, hits, and evictions.
    let (scale_slots, n_batches, batch_size, expected_ghosts) = if cfg!(miri) {
        (64u32, 4u64, 20usize, 16usize)
    } else {
        (10_000u32, 105u64, 100usize, 500usize)
    };
    let scale_raw_len = if cfg!(miri) { 8usize } else { 128usize };
    let cfg_10k = TileCacheConfig::new(64 * 1024 * 1024, scale_slots).unwrap();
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

    // Admit distinct tiles exceeding `scale_slots` (filling live slots + Ghost evictions).
    let mut id = 10_000u64;
    for batch_idx in 0..n_batches {
        let mut batch = Vec::with_capacity(batch_size);
        for j in 0..batch_size {
            let s = shapes[(batch_idx as usize + j) % shapes.len()];
            let rect = TileRect {
                x: (j as u32) * 256,
                y: 0,
                w: s.w,
                h: s.h,
            };
            batch.push((rect, [id, id + 1, id + 2, id + 3], [None; 4], 0u8));
            id += 4;
        }
        drive_tile2d_frame(
            &mut srv_10k,
            &mut cli_10k,
            &batch,
            scale_raw_len,
            false,
            CompressionMode::Lossless,
        );
    }
    assert_eq!(srv_10k.occupied_slots(), scale_slots as usize);
    assert_eq!(cli_10k.occupied_slots(), scale_slots as usize);
    assert_eq!(srv_10k.ghost_len(), expected_ghosts);
    assert!(
        srv_10k.metadata_bytes() < 3 * 1024 * 1024,
        "flat directory should stay compact (< 3 MiB), got {} B",
        srv_10k.metadata_bytes()
    );

    // Re-hit live tiles from the latest batch and assert 100% cache hit rate & lockstep.
    let mut hit_batch = Vec::with_capacity(batch_size);
    let last_start = id - (batch_size as u64) * 4;
    let last_batch_idx = (n_batches - 1) as usize;
    for j in 0..batch_size {
        let s = shapes[(last_batch_idx + j) % shapes.len()];
        let tid = last_start + (j as u64) * 4;
        hit_batch.push((
            TileRect {
                x: (j as u32) * 256,
                y: 0,
                w: s.w,
                h: s.h,
            },
            [tid, tid + 1, tid + 2, tid + 3],
            [None; 4],
            0u8,
        ));
    }
    let (hit_acts, _) = drive_tile2d_frame(
        &mut srv_10k,
        &mut cli_10k,
        &hit_batch,
        scale_raw_len,
        false,
        CompressionMode::Lossless,
    );
    assert_eq!(hit_acts.len(), batch_size);
    assert!(
        hit_acts
            .iter()
            .all(|a| matches!(a, TileCacheAction::Hit(_))),
        "expected 100% live hits"
    );

    // Clear drops all oversized backing memory cleanly (small <= 2048-slot
    // tables retain backing by design; oversized drop is verified in
    // `test_flat_server_slot_compactness_and_metadata_hygiene`).
    srv_10k.clear();
    if !cfg!(miri) {
        assert_eq!(srv_10k.metadata_bytes(), 0);
    }
    assert_eq!(srv_10k.index_len(), 0);
    assert_eq!(srv_10k.occupied_slots(), 0);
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
        &[
            (r0, [10, 11, 12, 13], [None; 4], 0),
            (r1, [20, 0, 0, 0], [None; 4], 0),
        ],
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

#[test]
fn test_claimed_l1_slot_commit_and_drop_auto_invalidation() {
    let mut cli = ClientTileCache::new();
    cli.apply_header_ops(Some(TileCacheConfig::DEFAULT))
        .unwrap();
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 4,
    };
    let payload = make_synthetic_payload(42, 64);

    // Admit slot 0 into L2 and trigger an L2->L1 promote job via a hit.
    cli.commit_frame_s3fifo(
        &[],
        vec![Some(FramePut {
            put: CachePut::small(0),
            rect,
            payload,
        })],
        false,
    )
    .unwrap();
    let hit_raw = CacheHitRef {
        slot_id: 0,
        region: CacheHitRegion::Full,
    }
    .to_u24()
    .unwrap()
        + 1;
    let hit_refs = [AtomicU32::new(hit_raw)];

    // 1. Uncommitted drop (e.g. early `?` error during decode) auto-invalidates
    //    and releases memory without exposing uninitialized pixels.
    let plan_drop = cli
        .prepare_step2_hits(&hit_refs, &[rect], &[], false)
        .unwrap();
    assert_eq!(plan_drop.l1_promote_jobs.len(), 1);
    {
        let (sync_l1, _) = cli.step2_views();
        let job = plan_drop.l1_promote_jobs[0];
        // SAFETY: Exclusive single-threaded ownership of `job.l1_idx`.
        let mut claimed = unsafe { sync_l1.claim_l1_slot(0, job) };
        let mut view = claimed.pixels_spare_view_mut();
        assert_eq!(view.width(), 8);
        assert_eq!(view.height(), 4);
        // Partially write row 0 only, then drop without committing.
        view.row_mut(0)[0].write(Vec4u8(9, 8, 7, 255));
        drop(claimed);
    }
    cli.finalize_step2_promotions(&plan_drop.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);
    assert_eq!(cli.l1_slot_buf_info(0), None);

    // 2. Panic unwind before `commit` also auto-invalidates via `Drop`.
    let plan_panic = cli
        .prepare_step2_hits(&hit_refs, &[rect], &[], false)
        .unwrap();
    assert_eq!(plan_panic.l1_promote_jobs.len(), 1);
    {
        let (sync_l1, _) = cli.step2_views();
        let job = plan_panic.l1_promote_jobs[0];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: Exclusive single-threaded ownership of `job.l1_idx`.
            let mut claimed = unsafe { sync_l1.claim_l1_slot(0, job) };
            let mut view = claimed.pixels_spare_view_mut();
            view.row_mut(0)[0].write(Vec4u8(1, 2, 3, 255));
            panic!("simulated decode panic");
        }));
        assert!(caught.is_err());
    }
    cli.finalize_step2_promotions(&plan_panic.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 0);
    assert_eq!(cli.l1_used_bytes(), 0);
    assert_eq!(cli.l1_capacity_bytes(), 0);
    assert_eq!(cli.l1_slot_buf_info(0), None);

    // 3. Successful decode + `commit` publishes initialized pixels and exposes
    //    them via `SyncL1Slots::hit_src` on the next frame.
    let plan_ok = cli
        .prepare_step2_hits(&hit_refs, &[rect], &[], false)
        .unwrap();
    assert_eq!(plan_ok.l1_promote_jobs.len(), 1);
    let expected_row = [Vec4u8(11, 22, 33, 255); 8];
    {
        let (sync_l1, _) = cli.step2_views();
        let job = plan_ok.l1_promote_jobs[0];
        // SAFETY: Exclusive single-threaded ownership of `job.l1_idx`.
        let mut claimed = unsafe { sync_l1.claim_l1_slot(0, job) };
        {
            let mut view = claimed.pixels_spare_view_mut();
            for ry in 0..view.height() {
                view.row_mut(ry).write_copy_of_slice(&expected_row);
            }
        }
        // SAFETY: All `8 * 4` pixels were written above.
        let committed = unsafe { claimed.commit() };
        assert_eq!(committed.len(), 32);
        assert!(committed.iter().all(|&p| p == expected_row[0]));
    }
    cli.finalize_step2_promotions(&plan_ok.l1_promote_jobs);
    assert_eq!(cli.l1_occupied_slots(), 1);
    assert_eq!(cli.l1_used_bytes(), 32 * 4);

    let plan_warm = cli
        .prepare_step2_hits(&hit_refs, &[rect], &[], false)
        .unwrap();
    assert_eq!(plan_warm.l1_ready_hits.len(), 1);
    let (sync_l1, _) = cli.step2_views();
    // SAFETY: `l1_ready_hits[0]` is a validated occupied L1 slot.
    let (src_px, stride) = unsafe { sync_l1.hit_src(plan_warm.l1_ready_hits[0]) };
    assert_eq!(stride, 8);
    assert_eq!(&src_px[..8], &expected_row);
}

#[test]
fn test_slot_scans_band_disjoint_parallel_writes() {
    let mut scans = SlotScans::new(8, TileHashKey::from_seed(99));
    std::thread::scope(|s| {
        for band in 0..2usize {
            let scans_ref = &scans;
            s.spawn(move || {
                let base = band * 4;
                {
                    // SAFETY: Bands `0..4` and `4..8` are strictly disjoint.
                    let mut slice = unsafe { scans_ref.band_mut(base, 4) };
                    for col in 0..4 {
                        slice.write(
                            col,
                            TileHashResult {
                                hash: make_hash((base + col + 1) as u64),
                                meta: RectScanMeta::EMPTY,
                            },
                        );
                    }
                }
                // SAFETY: This thread owns `base..base + 4` and finished writing.
                let readback = unsafe { scans_ref.band(base, 4) };
                for (col, entry) in readback.iter().enumerate() {
                    assert_eq!(entry.hash, make_hash((base + col + 1) as u64));
                }
            });
        }
    });
    for (idx, entry) in scans.as_slice().iter().enumerate() {
        assert_eq!(entry.hash, make_hash((idx + 1) as u64));
    }
}

#[test]
#[should_panic(expected = "out of bounds")]
fn test_slot_scans_band_mut_rejects_oob() {
    let scans = SlotScans::new(4, TileHashKey::from_seed(1));
    // SAFETY: Testing bounds assertion before any dereference.
    let _ = unsafe { scans.band_mut(2, 3) };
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
        cli.apply_header_ops(Some(reset)).unwrap();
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
        quality: q(90),
        subsamp: JpegSubsamp::Sub444,
    };
    let q85_420 = CompressionMode::Hybrid {
        quality: q(85),
        subsamp: JpegSubsamp::Sub420,
    };
    let q70_420 = CompressionMode::Hybrid {
        quality: q(70),
        subsamp: JpegSubsamp::Sub420,
    };
    let q90_420 = CompressionMode::Hybrid {
        quality: q(90),
        subsamp: JpegSubsamp::Sub420,
    };
    let q85_444 = CompressionMode::Hybrid {
        quality: q(85),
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
        quality: q(85),
        subsamp: JpegSubsamp::Sub420,
    };
    let q90_444 = CompressionMode::Hybrid {
        quality: q(90),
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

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
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::L2_SLOT_OVERHEAD_BYTES;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::MAX_TILE_CACHE_L2_BYTES;
use crate::serialization::framing::MAX_TILE_CACHE_SLOTS;
use crate::serialization::framing::MAX_WIRE_TILE_CACHE_SLOTS;
use crate::serialization::framing::TilePayload;

fn make_hash(id: u64) -> TileHash {
    let mut h = [0u8; 16];
    h[..8].copy_from_slice(&id.to_le_bytes());
    h[8..16].copy_from_slice(&id.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
    h
}

fn make_synthetic_payload(id: u64, raw_len: usize) -> TilePayload {
    let mut data = vec![0u8; raw_len];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (id as u8).wrapping_add(i as u8);
    }
    TilePayload::Leaf(LeafPayload::Jpeg {
        data,
        alpha: AlphaChannel::Omitted,
    })
}

fn drive_server_strip_frame(
    srv: &mut ServerTileCache,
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
    let hashes: Vec<TileHash> = tile_ids.iter().map(|&id| make_hash(id)).collect();

    let plan = srv.plan_frame(
        &entries,
        None,
        &hashes,
        has_alpha,
        CompressionMode::Lossless,
    );
    let n = plan.tile_rects.len();
    let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let mut hits = 0usize;
    let mut puts = Vec::new();
    for (tile_idx, action) in plan.actions.iter().enumerate() {
        match *action {
            TileCacheAction::Hit(_) => {
                hits += 1;
            },
            TileCacheAction::Put(put) => {
                let payload = make_synthetic_payload(tile_ids[tile_idx], raw_payload_bytes);
                let l2_bytes = payload.l2_cached_bytes();
                put_results[tile_idx].store(pack_put_result(l2_bytes, 0), Ordering::Relaxed);
                puts.push(put);
            },
            TileCacheAction::Uncached => {},
        }
    }
    let put_count = puts.len();
    srv.commit_frame(&plan, &put_results, has_alpha, CompressionMode::Lossless);
    assert!(srv.used_bytes() <= srv.config().l2_budget_bytes as usize);
    (hits, put_count, puts)
}

fn drive_server_tile2d_frame(
    srv: &mut ServerTileCache,
    tiles: &[(TileRect, [u64; 4], u8)],
    raw_payload_bytes: usize,
    has_alpha: bool,
    mode: CompressionMode,
) -> (Vec<TileCacheAction>, Vec<TileRect>) {
    let mut entries = Vec::with_capacity(tiles.len());
    let mut hashes = Vec::new();
    for &(rect, qids, _) in tiles {
        let (_, n_quads) = tile_quadrants(rect);
        let mut quad_slots = [0usize; 4];
        for q in 0..n_quads {
            quad_slots[q] = hashes.len();
            hashes.push(make_hash(qids[q]));
        }
        entries.push(BaseScanEntry::Tile2D {
            rect,
            quad_slots,
            n_quads,
        });
    }

    let plan = srv.plan_frame(&entries, None, &hashes, has_alpha, mode);
    let n = plan.tile_rects.len();
    let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    for (tile_idx, action) in plan.actions.iter().enumerate() {
        if let TileCacheAction::Put(_) = *action {
            let promo_mask = tiles
                .iter()
                .find(|&&(r, ..)| r == plan.tile_rects[tile_idx])
                .map_or(0, |t| t.2);
            let payload = make_synthetic_payload(tile_idx as u64 + 1, raw_payload_bytes);
            put_results[tile_idx].store(
                pack_put_result(payload.l2_cached_bytes(), promo_mask),
                Ordering::Relaxed,
            );
        }
    }
    srv.commit_frame(&plan, &put_results, has_alpha, mode);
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
fn test_s3fifo_server_scan_resistance_and_ghost_promotion() {
    let raw_len = 128usize;
    let tile_cost = raw_len + L2_SLOT_OVERHEAD_BYTES;
    assert_eq!(tile_cost, 256);
    let capacity_tiles = 20usize;
    let cfg = TileCacheConfig::new((tile_cost * capacity_tiles) as u32, 64).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);

    let init_ids: Vec<u64> = (1..=20).collect();
    let (h0, p0, puts0) = drive_server_strip_frame(&mut srv, &init_ids, raw_len, false);
    assert_eq!(h0, 0);
    assert_eq!(p0, 20);
    assert!(puts0.iter().all(|p| !p.admit_main));
    assert_eq!(srv.small_slots(), 20);
    assert_eq!(srv.main_slots(), 0);
    assert_eq!(srv.ghost_len(), 0);

    let (h_ev, p_ev, _) = drive_server_strip_frame(&mut srv, &[21, 22], raw_len, false);
    assert_eq!(h_ev, 0);
    assert_eq!(p_ev, 2);
    assert_eq!(srv.ghost_len(), 2);

    let (h1, p1, puts1) = drive_server_strip_frame(&mut srv, &[1, 2], raw_len, false);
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
    drive_server_strip_frame(&mut srv, &working_set, raw_len, false);
    drive_server_strip_frame(&mut srv, &working_set, raw_len, false);
    let (warm_hits, _, _) = drive_server_strip_frame(&mut srv, &working_set, raw_len, false);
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
        let (sh, _, _) = drive_server_strip_frame(&mut srv, &scan_ids, raw_len, false);
        assert_eq!(sh, 0);
        for &id in &scan_ids {
            assert!(!lru_access(&mut lru, id));
        }
    }
    assert!(srv.main_slots() >= working_set.len());

    let (s3_ret_hits, s3_ret_puts, _) =
        drive_server_strip_frame(&mut srv, &working_set, raw_len, false);
    let lru_ret_hits = working_set
        .iter()
        .filter(|&&id| lru_access(&mut lru, id))
        .count();
    assert_eq!(s3_ret_hits, working_set.len());
    assert_eq!(s3_ret_puts, 0);
    assert_eq!(lru_ret_hits, 0);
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
    let run_strip =
        |srv: &mut ServerTileCache, items: &[(TileRect, u64)]| -> Vec<TileCacheAction> {
            let entries: Vec<BaseScanEntry> = items
                .iter()
                .enumerate()
                .map(|(i, &(rect, _))| BaseScanEntry::Strip1D { rect, slot_idx: i })
                .collect();
            let hashes: Vec<TileHash> = items.iter().map(|&(_, id)| make_hash(id)).collect();
            let plan = srv.plan_frame(&entries, None, &hashes, false, CompressionMode::Lossless);
            let n = plan.tile_rects.len();
            let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            for (idx, &act) in plan.actions.iter().enumerate() {
                if let TileCacheAction::Put(_) = act {
                    let payload = make_synthetic_payload(idx as u64 + 1, 128);
                    put_results[idx].store(
                        pack_put_result(payload.l2_cached_bytes(), 0),
                        Ordering::Relaxed,
                    );
                }
            }
            srv.commit_frame(&plan, &put_results, false, CompressionMode::Lossless);
            plan.actions
        };

    let acts0 = run_strip(&mut srv_edge, &[(strip_wide, 42), (strip_tall, 42)]);
    assert!(matches!(acts0[0], TileCacheAction::Put(p) if !p.admit_main));
    assert!(matches!(acts0[1], TileCacheAction::Put(p) if !p.admit_main));
    let acts1 = run_strip(&mut srv_edge, &[(tile_1x1, 42)]);
    assert!(matches!(acts1[0], TileCacheAction::Put(p) if !p.admit_main));
    assert_eq!(srv_edge.ghost_len(), 1);
    let acts2 = run_strip(&mut srv_edge, &[(strip_tall, 42), (strip_wide, 42)]);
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
    if !cfg!(miri) {
        let big_cfg = TileCacheConfig::new(16 * 1024 * 1024, 4096).unwrap();
        let mut srv_big = ServerTileCache::with_config(big_cfg);
        for batch in 0..25u64 {
            let ids: Vec<u64> = (0..100).map(|i| batch * 100 + i + 1).collect();
            drive_server_strip_frame(&mut srv_big, &ids, 128, false);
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
    g3.insert(seed, gkey(1), 3);
    g3.remove(seed, &gkey(3));
    assert_eq!(g3.len(), 2);
    g3.insert(seed, gkey(4), 3);
    assert!(g3.contains(seed, &gkey(2)));
    g3.insert(seed, gkey(5), 3);
    assert!(!g3.contains(seed, &gkey(2)));
    assert!(g3.contains(seed, &gkey(1)));
    assert!(g3.contains(seed, &gkey(4)));
    assert!(g3.contains(seed, &gkey(5)));
    assert_eq!(g3.slots.len(), 3);

    // Splittable 256x256 insert/evict churn with Ghost hits: arenas must stay
    // strictly bounded (`<= max_slots`).
    let raw_len = 384usize;
    let max_slots = if cfg!(miri) { 16u32 } else { 64u32 };
    let rounds = if cfg!(miri) { 20u64 } else { 250u64 };
    let batch_len = if cfg!(miri) { 6u64 } else { 20u64 };
    let cfg = TileCacheConfig::new(max_slots * 512, max_slots).unwrap();
    let mut srv = ServerTileCache::with_config(cfg);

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
        let (acts, _) =
            drive_server_tile2d_frame(&mut srv, &batch, raw_len, false, CompressionMode::Lossless);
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
fn test_flat_server_subquads_hybrid_promotion_cold_fill_and_scale() {
    let cfg_sub = TileCacheConfig::new(4 * 1024 * 1024, 1024).unwrap();
    let mut srv_sub = ServerTileCache::with_config(cfg_sub);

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
        quality: 85,
        subsamp: JpegSubsamp::Sub420,
    };
    let hybrid_444 = CompressionMode::Hybrid {
        quality: 85,
        subsamp: JpegSubsamp::Sub444,
    };
    let hybrid_q75 = CompressionMode::Hybrid {
        quality: 75,
        subsamp: JpegSubsamp::Sub420,
    };

    let (acts_init, _) = drive_server_tile2d_frame(
        &mut srv_sub,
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

    // Hybrid lossless/lossy quadrant promotion isolation on `slot_256x256`.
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
            srv_sub.lookup(make_hash(id), 128, 128, false, hybrid_q75),
            None
        );
        assert_eq!(
            srv_sub.lookup(make_hash(id), 128, 128, false, hybrid_420),
            Some(CacheHitRef {
                slot_id: slot_256x256,
                region: exp_reg,
            })
        );
    }

    // `ColdFillDedup` reuse (Lossless fast path, Hybrid fallback, and `abort_cold_fill`).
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

    // 10k-slot scale check (scaled down under Miri).
    if !cfg!(miri) {
        let cfg_10k = TileCacheConfig::new(64 * 1024 * 1024, 10_000).unwrap();
        let mut srv_10k = ServerTileCache::with_config(cfg_10k);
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
            drive_server_tile2d_frame(&mut srv_10k, &batch, 128, false, CompressionMode::Lossless);
        }
        assert_eq!(srv_10k.occupied_slots(), 10_000);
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
        let (hit_acts, _) = drive_server_tile2d_frame(
            &mut srv_10k,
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

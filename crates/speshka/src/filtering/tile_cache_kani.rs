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

//! Kani bounded model-checking proofs for S3-FIFO lockstep tile caching,
//! partial-quadrant promotion masks, and in-band reset cap enforcement.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use hashbrown::HashTable;

use super::ClientTileCache;
use super::FX_MIX_K;
use super::GhostDir;
use super::GhostKey;
use super::L2Slot;
use super::LOSSY_MASK_FULL;
use super::LOSSY_MASK_SPLIT;
use super::NONE_SLOT;
use super::PROMOTE_ALL;
use super::PROMOTE_PRIMARY;
use super::RECYCLE_SHARDS;
use super::RecycleShard;
use super::S3FIFO_MAX_FREQ;
use super::ServerSlot;
use super::ServerTileCache;
use super::TileQuality;
use super::extract_region_lossy_mask;
use super::pack_hit_ref;
use super::pack_put_result;
use super::payload_lossless_promotion_mask;
use super::payload_lossy_mask;
use super::quadrant_region;
use super::region_dims;
use super::should_evict_from_small;
use super::subsamp_rank;
use super::unpack_hit_ref;
use super::unpack_put_result;
use crate::filtering::tile_hash::TileHash;
use crate::filtering::tile_hash::TileHashKey;
use crate::format::AlphaChannel;
use crate::format::CacheHitRef;
use crate::format::CacheHitRegion;
use crate::format::CachePut;
use crate::format::CompressionMode;
use crate::format::JpegQuality;
use crate::format::JpegSubsamp;
use crate::format::LeafPayload;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::SubTile;
use crate::format::TileCacheConfig;
use crate::format::TilePayload;
use crate::format::TileRect;
use crate::format::tile_quadrants;

#[allow(dead_code)]
fn stub_backtrace_fmt(
    _: &std::backtrace::Backtrace,
    _: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    Ok(())
}

#[allow(dead_code)]
fn stub_fmt_format(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

#[allow(dead_code)]
fn stub_remove_index_if_matches(_srv: &mut ServerTileCache, _hash: u64, _expected_packed: u32) {}

#[allow(dead_code)]
fn stub_ghost_insert(_ghost: &mut GhostDir, _seed: u64, _key: GhostKey, _cap: usize) {}

#[allow(dead_code)]
fn stub_evict_l2_slot(cli: &mut ClientTileCache, slot_id: u32) {
    let prev = std::mem::replace(&mut cli.l2_slots[slot_id as usize], L2Slot::Empty);
    let L2Slot::Occupied(entry) = prev else {
        unreachable!("evict_l2_slot called on non-occupied slot");
    };
    assert_eq!(entry.l1_idx, NONE_SLOT);
    cli.l2_used_bytes -= entry.l2_bytes;
    cli.l2_occupied_count -= 1;
    // All payloads in the lockstep proof are stack-only `LeafPayload::Solid`,
    // so forgetting avoids CBMC expanding drop glue for unused heap variants.
    std::mem::forget(entry);
}

#[allow(dead_code)]
fn stub_trim_l1_capacity(_cli: &mut ClientTileCache) {}

#[allow(dead_code)]
unsafe fn stub_realloc_nonnull(
    _ptr: std::ptr::NonNull<u8>,
    _layout: std::alloc::Layout,
    _new_size: usize,
) -> *mut u8 {
    unreachable!("pre-allocated Vec/VecDeque must not reallocate")
}

#[allow(dead_code)]
fn stub_hash_tile_meta(_seed: u64, hash: TileHash, _meta: u64) -> u64 {
    let id = u64::from(hash[0]);
    (id << 57) | id
}

fn any_subsamp() -> JpegSubsamp {
    match kani::any::<u8>() % 3 {
        0 => JpegSubsamp::Sub420,
        1 => JpegSubsamp::Sub422,
        _ => JpegSubsamp::Sub444,
    }
}

fn any_quality() -> JpegQuality {
    let raw: u8 = kani::any();
    kani::assume((1..=100).contains(&raw));
    JpegQuality::new_checked(raw).unwrap()
}

fn any_region() -> CacheHitRegion {
    match kani::any::<u8>() % 5 {
        0 => CacheHitRegion::Full,
        1 => CacheHitRegion::TopLeft,
        2 => CacheHitRegion::TopRight,
        3 => CacheHitRegion::BottomLeft,
        _ => CacheHitRegion::BottomRight,
    }
}

fn deterministic_server_cache(config: TileCacheConfig) -> ServerTileCache {
    ServerTileCache {
        config: config.clamped(),
        slots: Vec::with_capacity(4),
        free_slots: Vec::with_capacity(4),
        sub_hashes: Vec::new(),
        free_sub_blocks: Vec::new(),
        index: HashTable::new(),
        frame_dedup: HashTable::new(),
        small_queue: VecDeque::with_capacity(4),
        main_queue: VecDeque::with_capacity(4),
        small_bytes: 0,
        main_bytes: 0,
        ghost: GhostDir::new(),
        hash_seed: FX_MIX_K,
        hash_key: TileHashKey::from_seed(1),
        used_bytes: 0,
        occupied_count: 0,
        evictions: 0,
        reset_pending: false,
    }
}

fn deterministic_client_cache(l2_config: TileCacheConfig) -> ClientTileCache {
    let clamped_l2 = l2_config.clamped();
    ClientTileCache {
        configured_l1_bytes: 0,
        configured_l2: clamped_l2,
        active_l2: clamped_l2,
        l2_slots: Vec::with_capacity(4),
        small_queue: VecDeque::with_capacity(4),
        main_queue: VecDeque::with_capacity(4),
        small_bytes: 0,
        main_bytes: 0,
        l2_used_bytes: 0,
        l2_occupied_count: 0,
        l1_entries: Vec::new(),
        l1_free_list: Vec::new(),
        l1_lru_head: NONE_SLOT,
        l1_lru_tail: NONE_SLOT,
        l1_used_bytes: 0,
        l1_occupied_count: 0,
        l1_gen: 0,
        recycled_256k: Box::new([const { RecycleShard(Mutex::new(Vec::new())) }; RECYCLE_SHARDS]),
        recycled_256k_count: AtomicUsize::new(0),
    }
}

fn synthetic_hash(id: u8) -> TileHash {
    let mut h = [0u8; 16];
    h[0] = id;
    h
}

fn assert_slot_parity(srv: &ServerTileCache, cli: &ClientTileCache, idx: usize) {
    let s_occ = srv.slots.get(idx).filter(|s| s.is_occupied());
    let c_occ = match cli.l2_slots.get(idx) {
        Some(L2Slot::Occupied(e)) => Some(e),
        Some(L2Slot::Empty) | None => None,
        Some(L2Slot::PendingPut(_)) => panic!("dangling PendingPut after commit"),
    };
    match (s_occ, c_occ) {
        (Some(s), Some(c)) => {
            assert_eq!(s.freq, c.freq);
            assert!(s.freq <= S3FIFO_MAX_FREQ);
            assert_eq!(s.bytes as usize, c.l2_bytes);
        },
        (None, None) => {},
        _ => panic!("server/client slot occupancy diverged"),
    }
}

fn assert_lockstep_parity(srv: &ServerTileCache, cli: &ClientTileCache) {
    assert_eq!(srv.occupied_slots(), cli.occupied_slots());
    assert_eq!(srv.used_bytes(), cli.used_bytes());
    assert_eq!(srv.small_slots(), cli.small_slots());
    assert_eq!(srv.main_slots(), cli.main_slots());
    assert_eq!(srv.small_bytes, cli.small_bytes);
    assert_eq!(srv.main_bytes, cli.main_bytes);
    assert_eq!(srv.small_bytes + srv.main_bytes, srv.used_bytes());
    assert_eq!(srv.small_slots() + srv.main_slots(), srv.occupied_slots());
    assert!(srv.used_bytes() <= srv.config().l2_budget_bytes as usize);
    assert!(srv.occupied_slots() <= srv.config().max_slots as usize);
    assert!(srv.ghost_len() <= srv.config().max_slots as usize);

    assert_eq!(srv.small_queue.len(), cli.small_queue.len());
    if !srv.small_queue.is_empty() {
        assert_eq!(srv.small_queue[0], cli.small_queue[0]);
    }
    if srv.small_queue.len() > 1 {
        assert_eq!(srv.small_queue[1], cli.small_queue[1]);
    }
    assert_eq!(srv.main_queue.len(), cli.main_queue.len());
    if !srv.main_queue.is_empty() {
        assert_eq!(srv.main_queue[0], cli.main_queue[0]);
    }
    if srv.main_queue.len() > 1 {
        assert_eq!(srv.main_queue[1], cli.main_queue[1]);
    }

    assert!(srv.slots.len() <= 4 && cli.l2_slots.len() <= 4);
    assert_slot_parity(srv, cli, 0);
    assert_slot_parity(srv, cli, 1);
    assert_slot_parity(srv, cli, 2);
    assert_slot_parity(srv, cli, 3);
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_s3fifo_queue_selection_quality_and_packing() {
    let cfg = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    }
    .clamped();
    let small_len: usize = kani::any();
    let small_bytes: usize = kani::any();
    let main_empty: bool = kani::any();
    let pick_small = should_evict_from_small(cfg, small_len, small_bytes, main_empty);
    if main_empty {
        assert!(pick_small);
    } else if small_len == 0 {
        assert!(!pick_small);
    }

    let q1 = any_quality();
    let q2 = any_quality();
    let s1 = any_subsamp();
    let s2 = any_subsamp();
    let lossy1 = TileQuality::Lossy {
        quality: q1,
        subsamp: s1,
    };
    assert!(TileQuality::Lossless.satisfies_mode(CompressionMode::Lossless));
    assert!(TileQuality::Lossless.satisfies_mode(CompressionMode::Video));
    assert!(
        TileQuality::Lossless.satisfies_mode(CompressionMode::Hybrid {
            quality: q2,
            subsamp: s2,
        })
    );
    assert!(!lossy1.satisfies_mode(CompressionMode::Lossless));
    assert!(!lossy1.satisfies_mode(CompressionMode::Video));
    assert_eq!(
        lossy1.satisfies_lossy(q2, s2),
        q1.get() >= q2.get() && subsamp_rank(s1) >= subsamp_rank(s2)
    );
    assert!(lossy1.satisfies_lossy(q1, s1));

    let l2_bytes: usize = kani::any();
    kani::assume((l2_bytes as u64) <= ((1u64 << 56) - 1));
    let promo_mask: u8 = kani::any();
    let packed = pack_put_result(l2_bytes, promo_mask);
    assert_eq!(unpack_put_result(packed), (l2_bytes, promo_mask));

    let slot_id: u32 = kani::any();
    kani::assume(slot_id < (1u32 << 29));
    let region = any_region();
    let hit = CacheHitRef { slot_id, region };
    assert_eq!(unpack_hit_ref(pack_hit_ref(hit)), hit);

    let parent_mask: u8 = kani::any();
    let extracted = extract_region_lossy_mask(parent_mask, region);
    if region == CacheHitRegion::Full {
        assert_eq!(extracted, parent_mask);
    } else {
        assert!(extracted == 0 || extracted == LOSSY_MASK_FULL);
    }

    let w: u32 = kani::any();
    let h: u32 = kani::any();
    kani::assume((1..=256).contains(&w) && (1..=256).contains(&h));
    kani::assume(w > SUBTILE_W as u32 || h > SUBTILE_H as u32);
    let parent = TileRect { x: 0, y: 0, w, h };
    let (quads, n_quads) = tile_quadrants(parent);
    assert!(n_quads == 2 || n_quads == 4);
    let mut area_sum = 0u32;
    for q in 0..n_quads {
        let qr = quads[q];
        let qreg = quadrant_region(parent, qr);
        assert_eq!(region_dims(w, h, qreg), (qr.w, qr.h));
        area_sum += qr.w * qr.h;
    }
    assert_eq!(area_sum, w * h);
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_partial_quadrant_promotion_and_lossy_mask() {
    let parent = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let (quads, n_quads) = tile_quadrants(parent);
    assert_eq!(n_quads, 4);

    let q_lossless: [bool; 4] = [kani::any(), kani::any(), kani::any(), kani::any()];
    let mut subs = Vec::with_capacity(4);
    let mut expected_promo = 0u8;
    let mut expected_lossy = LOSSY_MASK_SPLIT;
    for i in 0..4 {
        let bit = 1u8 << (quadrant_region(parent, quads[i]) as u8);
        let payload = if q_lossless[i] {
            expected_promo |= bit;
            LeafPayload::Solid([1, 2, 3, 0xFF])
        } else {
            expected_lossy |= bit;
            LeafPayload::Jpeg {
                quality: JpegQuality::DEFAULT,
                data: Vec::new(),
                alpha: AlphaChannel::Omitted,
            }
        };
        subs.push(SubTile {
            rect: quads[i],
            payload,
        });
    }
    let split = TilePayload::Split(subs);
    let promo = payload_lossless_promotion_mask(parent, &split);
    let lossy = payload_lossy_mask(parent, &split);
    assert_eq!(promo, expected_promo);
    assert_eq!(lossy, expected_lossy);
    assert_eq!(promo & PROMOTE_PRIMARY, 0);

    let slot = ServerSlot::new(
        synthetic_hash(1),
        200,
        NONE_SLOT,
        256,
        256,
        false,
        TileQuality::Lossy {
            quality: JpegQuality::DEFAULT,
            subsamp: JpegSubsamp::Sub420,
        },
        promo,
        0,
    );
    assert_eq!(slot.lossless_mask, promo & PROMOTE_ALL);
    assert!(matches!(
        slot.region_quality(CacheHitRegion::Full),
        TileQuality::Lossy { .. }
    ));
    for i in 0..4 {
        let region = quadrant_region(parent, quads[i]);
        let rq = slot.region_quality(region);
        assert_eq!(matches!(rq, TileQuality::Lossless), q_lossless[i]);
        assert_eq!(extract_region_lossy_mask(lossy, region) == 0, q_lossless[i]);
    }
}

#[kani::proof]
#[kani::unwind(34)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_client_tile_cache_reset_in_band_cap_enforcement() {
    let client_cfg = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    }
    .clamped();
    let req_cfg = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    };
    let mut cli = deterministic_client_cache(client_cfg);

    let req_valid = req_cfg.clamped().l2_budget_bytes == req_cfg.l2_budget_bytes
        && req_cfg.clamped().max_slots == req_cfg.max_slots;
    let within_cap = !req_cfg.is_enabled()
        || (client_cfg.is_enabled()
            && req_cfg.l2_budget_bytes <= client_cfg.l2_budget_bytes
            && req_cfg.max_slots <= client_cfg.max_slots);

    match cli.reset_in_band(req_cfg) {
        Ok(()) => {
            assert!(req_valid && within_cap);
            assert_eq!(cli.occupied_slots(), 0);
            assert_eq!(cli.used_bytes(), 0);
            let active = cli.active_l2();
            if req_cfg.is_enabled() {
                assert_eq!(active.l2_budget_bytes, req_cfg.l2_budget_bytes);
                assert_eq!(active.max_slots, req_cfg.max_slots);
            } else {
                assert!(!active.is_enabled());
            }
        },
        Err(_) => {
            assert!(!(req_valid && within_cap));
            let active = cli.active_l2();
            assert_eq!(active.l2_budget_bytes, client_cfg.l2_budget_bytes);
            assert_eq!(active.max_slots, client_cfg.max_slots);
        },
    }
}

fn server_admit_slot_s3fifo(
    srv: &mut ServerTileCache,
    put: CachePut,
    rect: TileRect,
    hash: TileHash,
    l2_bytes: usize,
) {
    if l2_bytes == 0 || l2_bytes > srv.config.l2_budget_bytes as usize {
        srv.free_slots.push(put.slot_id);
        return;
    }
    srv.evict_for_insert(l2_bytes);
    let idx = put.slot_id as usize;
    assert!(!srv.slots[idx].is_occupied());
    srv.slots[idx] = ServerSlot::new(
        hash,
        l2_bytes as u32,
        NONE_SLOT,
        rect.w,
        rect.h,
        false,
        TileQuality::Lossless,
        0,
        0,
    );
    srv.used_bytes += l2_bytes;
    srv.occupied_count += 1;
    if put.admit_main {
        srv.main_queue.push_back(put.slot_id);
        srv.main_bytes += l2_bytes;
    } else {
        srv.small_queue.push_back(put.slot_id);
        srv.small_bytes += l2_bytes;
    }
}

fn client_admit_slot_s3fifo(
    cli: &mut ClientTileCache,
    put: CachePut,
    rect: TileRect,
    l2_bytes: usize,
) {
    let budget = cli.active_l2.l2_budget_bytes as usize;
    let limit = cli.active_l2.slot_id_limit();
    if l2_bytes == 0 || l2_bytes > budget {
        return;
    }
    let idx = put.slot_id as usize;
    assert!(idx < limit);
    if cli.l2_slots.len() == idx {
        cli.l2_slots.push(L2Slot::Empty);
    }
    assert!(matches!(cli.l2_slots[idx], L2Slot::Empty));
    _ = cli.evict_l2_for_insert(l2_bytes);
    let prev = std::mem::replace(
        &mut cli.l2_slots[idx],
        L2Slot::Occupied(super::L2Entry {
            w: rect.w,
            h: rect.h,
            has_alpha: false,
            freq: 0,
            l2_bytes,
            l1_idx: NONE_SLOT,
            payload: TilePayload::Leaf(LeafPayload::Solid([0, 1, 2, 0xFF])),
        }),
    );
    assert!(matches!(prev, L2Slot::Empty));
    // `prev` is `L2Slot::Empty`; forgetting avoids CBMC expanding drop glue
    // for `TilePayload` heap variants.
    std::mem::forget(prev);
    cli.l2_used_bytes += l2_bytes;
    cli.l2_occupied_count += 1;
    if put.admit_main {
        cli.main_queue.push_back(put.slot_id);
        cli.main_bytes += l2_bytes;
    } else {
        cli.small_queue.push_back(put.slot_id);
        cli.small_bytes += l2_bytes;
    }
}

fn push_init_slot(
    srv: &mut ServerTileCache,
    cli: &mut ClientTileCache,
    rect: TileRect,
    id: usize,
    in_main: bool,
    freq: u8,
    l2_bytes: usize,
) {
    let slot_id = srv.alloc_fresh_slot_id().unwrap();
    assert_eq!(slot_id as usize, id);
    kani::assume(freq <= S3FIFO_MAX_FREQ);
    kani::assume(l2_bytes >= 1 && srv.used_bytes + l2_bytes <= srv.config.l2_budget_bytes as usize);

    srv.slots[id] = ServerSlot::new(
        synthetic_hash(id as u8),
        l2_bytes as u32,
        NONE_SLOT,
        rect.w,
        rect.h,
        false,
        TileQuality::Lossless,
        0,
        0,
    );
    srv.slots[id].freq = freq;
    srv.used_bytes += l2_bytes;
    srv.occupied_count += 1;

    cli.l2_slots.push(L2Slot::Occupied(super::L2Entry {
        w: rect.w,
        h: rect.h,
        has_alpha: false,
        freq,
        l2_bytes,
        l1_idx: NONE_SLOT,
        payload: TilePayload::Leaf(LeafPayload::Solid([id as u8, 1, 2, 0xFF])),
    }));
    cli.l2_used_bytes += l2_bytes;
    cli.l2_occupied_count += 1;

    if in_main {
        srv.main_queue.push_back(slot_id);
        srv.main_bytes += l2_bytes;
        cli.main_queue.push_back(slot_id);
        cli.main_bytes += l2_bytes;
    } else {
        srv.small_queue.push_back(slot_id);
        srv.small_bytes += l2_bytes;
        cli.small_queue.push_back(slot_id);
        cli.small_bytes += l2_bytes;
    }
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(ClientTileCache::evict_l2_slot, stub_evict_l2_slot)]
#[kani::stub(ClientTileCache::trim_l1_capacity, stub_trim_l1_capacity)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
fn verify_s3fifo_small_capacity_server_client_lockstep() {
    // S3-FIFO lockstep proof for a full Small queue (`small = [0, 1]`,
    // `max_slots = 2`) across both byte-bound (`300 B`) and slot-bound
    // (`600 B`) budgets: `freq0` in `0..=1` exercises both immediate
    // Small->Ghost eviction (`freq0 == 0`) and Small->Main promotion
    // (`freq0 == 1`, followed by evicting slot `1` from Small), while
    // `admit_main` exercises both cold Small and ghost Main re-admission
    // across real `ServerTileCache::evict_for_insert` and
    // `ClientTileCache::evict_l2_for_insert`.
    let cfg = TileCacheConfig {
        l2_budget_bytes: if kani::any() { 300 } else { 600 },
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    let mut cli = deterministic_client_cache(cfg);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };

    let freq0: u8 = kani::any();
    kani::assume(freq0 <= 1);
    let b0: usize = if kani::any() { 132 } else { 150 };
    let b1: usize = if kani::any() { 132 } else { 150 };
    push_init_slot(&mut srv, &mut cli, rect, 0, false, freq0, b0);
    push_init_slot(&mut srv, &mut cli, rect, 1, false, 0, b1);

    let slot_id = srv
        .alloc_fresh_slot_id()
        .expect("headroom slot must be available");
    let put = CachePut {
        slot_id,
        admit_main: kani::any(),
    };
    let need_bytes: usize = if kani::any() { 132 } else { 150 };
    server_admit_slot_s3fifo(&mut srv, put, rect, synthetic_hash(9), need_bytes);
    client_admit_slot_s3fifo(&mut cli, put, rect, need_bytes);
    assert_lockstep_parity(&srv, &cli);

    // Avoid unwinding the 32-element `recycled_256k` and `TilePayload` drops.
    std::mem::forget(cli);
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(ClientTileCache::evict_l2_slot, stub_evict_l2_slot)]
#[kani::stub(ClientTileCache::trim_l1_capacity, stub_trim_l1_capacity)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
fn verify_s3fifo_main_second_chance_and_ghost_lockstep() {
    // S3-FIFO lockstep proof for Main second-chance decrement/requeue and
    // eviction (`main = [0, 1]`, `max_slots = 2`): `freq0` in `0..=S3FIFO_MAX_FREQ`
    // covers both immediate Main eviction (`freq0 == 0`) and second-chance
    // decrement (`freq0 > 0` -> `freq0 - 1`, requeued to Main tail, evicting
    // slot `1`) with symbolic `admit_main` (cold Small vs ghost Main).
    let cfg = TileCacheConfig {
        l2_budget_bytes: if kani::any() { 300 } else { 600 },
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    let mut cli = deterministic_client_cache(cfg);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };

    let freq0: u8 = kani::any();
    kani::assume(freq0 <= S3FIFO_MAX_FREQ);
    let b0: usize = if kani::any() { 132 } else { 150 };
    let b1: usize = if kani::any() { 132 } else { 150 };
    push_init_slot(&mut srv, &mut cli, rect, 0, true, freq0, b0);
    push_init_slot(&mut srv, &mut cli, rect, 1, true, 0, b1);

    let slot_id = srv
        .alloc_fresh_slot_id()
        .expect("headroom slot must be available");
    let put = CachePut {
        slot_id,
        admit_main: kani::any(),
    };
    let need_bytes: usize = if kani::any() { 132 } else { 150 };
    server_admit_slot_s3fifo(&mut srv, put, rect, synthetic_hash(9), need_bytes);
    client_admit_slot_s3fifo(&mut cli, put, rect, need_bytes);
    assert_lockstep_parity(&srv, &cli);

    std::mem::forget(cli);
}

#[kani::proof]
#[kani::unwind(34)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_s3fifo_reset_for_peer_lockstep() {
    let cfg = TileCacheConfig {
        l2_budget_bytes: 600,
        max_slots: 4,
    };
    let mut srv = deterministic_server_cache(cfg);
    let mut cli = deterministic_client_cache(cfg);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };

    let put = CachePut {
        slot_id: srv.alloc_fresh_slot_id().unwrap(),
        admit_main: kani::any(),
    };
    server_admit_slot_s3fifo(&mut srv, put, rect, synthetic_hash(1), 132);
    assert_eq!(srv.occupied_slots(), 1);
    assert_eq!(srv.used_bytes(), 132);

    srv.reset_for_peer();
    let pending = srv.take_reset_pending();
    assert_eq!(pending, Some(cfg));
    assert_eq!(srv.take_reset_pending(), None);
    cli.apply_header_ops(pending).unwrap();
    assert_eq!(srv.occupied_slots(), 0);
    assert_eq!(srv.used_bytes(), 0);
    assert_lockstep_parity(&srv, &cli);
}

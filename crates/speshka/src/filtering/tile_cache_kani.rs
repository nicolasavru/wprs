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
//! partial-quadrant promotion masks, in-band reset cap enforcement, XOR
//! `state_digest` lockstep, `ServerTileCache` WAL rollback exactness,
//! WAL ring resume/prune invariants, and `ClientTileCache` `l1_free_list`
//! uniqueness and disjointness.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use hashbrown::HashTable;

use super::ClientTileCache;
use super::FX_MIX_K;
use super::GhostDir;
use super::GhostKey;
use super::L1_THRASH_EWMA_INIT_Q8;
use super::L1Entry;
use super::L1PromoteJob;
use super::L2Entry;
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
use super::TileHashBuildHasher;
use super::TileQuality;
use super::extract_region_lossy_mask;
use super::pack_hit_ref;
use super::pack_put_result_with_dict;
use super::payload_lossless_promotion_mask;
use super::payload_lossy_mask;
use super::quadrant_region;
use super::region_dims;
use super::should_evict_from_small;
use super::subsamp_rank;
use super::unpack_hit_ref;
use super::unpack_put_result;
use crate::filtering::band_dict::ClientBandDictTable;
use crate::filtering::band_dict::ServerBandDictTable;
use crate::filtering::tile_cache_wal::CommitPutUndo;
use crate::filtering::tile_cache_wal::ServerTileCacheWal;
use crate::filtering::tile_cache_wal::WalRecorder;
use crate::filtering::tile_cache_wal::slot_digest_term;
use crate::filtering::tile_cache_wal::slot_digest_term_delta;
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
fn stub_remove_index_if_matches(
    _srv: &mut ServerTileCache,
    _hash: u64,
    _expected_packed: u32,
) -> bool {
    false
}

#[allow(dead_code)]
fn stub_ghost_insert(
    _ghost: &mut GhostDir,
    _seed: u64,
    _key: GhostKey,
    _cap: usize,
    _wal: Option<&mut WalRecorder>,
) {
}

#[allow(dead_code)]
fn stub_evict_l2_slot(cli: &mut ClientTileCache, slot_id: u32) {
    let prev = std::mem::replace(&mut cli.l2_slots[slot_id as usize], L2Slot::Empty);
    let L2Slot::Occupied(entry) = prev else {
        unreachable!("evict_l2_slot called on non-occupied slot");
    };
    assert_eq!(entry.l1_idx, NONE_SLOT);
    cli.state_digest ^= slot_digest_term(
        slot_id,
        entry.l2_bytes,
        entry.freq,
        entry.in_main,
        entry.dict_id,
    );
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
        slot_dict_ids: Vec::with_capacity(4),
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
        hash_key: TileHashKey::from_kani_raw([1; 16]),
        used_bytes: 0,
        occupied_count: 0,
        evictions: 0,
        reset_pending: false,
        band_dicts: ServerBandDictTable::new(),
        state_digest: 0,
        wal: ServerTileCacheWal::with_kani_capacity(4),
    }
}

fn deterministic_client_cache(l1_bytes: usize, l2_config: TileCacheConfig) -> ClientTileCache {
    let clamped_l2 = l2_config.clamped();
    ClientTileCache {
        configured_l1_bytes: l1_bytes,
        configured_l2: clamped_l2,
        active_l2: clamped_l2,
        l2_slots: Vec::with_capacity(4),
        small_queue: VecDeque::with_capacity(4),
        main_queue: VecDeque::with_capacity(4),
        small_bytes: 0,
        main_bytes: 0,
        l2_used_bytes: 0,
        l2_occupied_count: 0,
        l1_entries: Vec::with_capacity(4),
        l1_free_list: Vec::with_capacity(4),
        l1_lru_head: NONE_SLOT,
        l1_lru_tail: NONE_SLOT,
        l1_used_bytes: 0,
        l1_occupied_count: 0,
        l1_gen: 1,
        l1_ewma_hit_q8: L1_THRASH_EWMA_INIT_Q8,
        l1_bypass_remaining: 0,
        recycled_256k: Box::new([const { RecycleShard(Mutex::new(Vec::new())) }; RECYCLE_SHARDS]),
        recycled_256k_count: AtomicUsize::new(0),
        band_dicts: ClientBandDictTable::new(),
        state_digest: 0,
        hasher: TileHashBuildHasher { seed: FX_MIX_K },
    }
}

fn synthetic_hash(id: u8) -> TileHash {
    let mut h = [0u8; 16];
    h[0] = id;
    h
}

fn recompute_server_digest(srv: &ServerTileCache) -> u64 {
    let mut acc = 0u64;
    for (idx, slot) in srv.slots.iter().enumerate() {
        if slot.is_occupied() {
            let dict_id = srv.slot_dict_ids.get(idx).copied().unwrap_or(0);
            acc ^= slot_digest_term(
                idx as u32,
                slot.bytes as usize,
                slot.freq,
                slot.is_in_main(),
                dict_id,
            );
        }
    }
    acc
}

fn recompute_client_digest(cli: &ClientTileCache) -> u64 {
    let mut acc = 0u64;
    for (idx, slot) in cli.l2_slots.iter().enumerate() {
        if let L2Slot::Occupied(entry) = slot {
            acc ^= slot_digest_term(
                idx as u32,
                entry.l2_bytes,
                entry.freq,
                entry.in_main,
                entry.dict_id,
            );
        }
    }
    acc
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
            assert_eq!(s.is_in_main(), c.in_main);
            assert_eq!(s.bytes as usize, c.l2_bytes);
            assert_eq!(srv.slot_dict_ids.get(idx).copied().unwrap_or(0), c.dict_id);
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
    assert_eq!(srv.state_digest(), cli.state_digest());
    assert_eq!(srv.state_digest(), recompute_server_digest(srv));
    assert_eq!(cli.state_digest(), recompute_client_digest(cli));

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
    kani::assume((l2_bytes as u64) <= ((1u64 << 24) - 1));
    let promo_mask: u8 = kani::any();
    let dict_id: u32 = kani::any();
    let packed = pack_put_result_with_dict(l2_bytes, promo_mask, dict_id);
    assert_eq!(unpack_put_result(packed), (l2_bytes, promo_mask, dict_id));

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
fn verify_slot_digest_term_xor_delta_and_self_inverse() {
    // Exercise both low (`0, 132, 0`) and extreme (`u32::MAX, (1<<24)-1, u32::MAX`)
    // slot coordinates with real `splitmix64`, keeping `(old_freq, old_in_main,
    // new_freq, new_in_main, acc)` symbolic without 128-bit multiplier blowup.
    let (slot_id, l2_bytes, dict_id): (u32, usize, u32) = if kani::any() {
        (0, 132, 0)
    } else {
        (u32::MAX, (1usize << 24) - 1, u32::MAX)
    };
    let old_freq: u8 = if kani::any() {
        kani::any::<u8>() & 3
    } else {
        u8::MAX
    };
    let old_in_main: bool = kani::any();
    let new_freq: u8 = if kani::any() {
        kani::any::<u8>() & 3
    } else {
        u8::MAX
    };
    let new_in_main: bool = kani::any();

    let old_term = slot_digest_term(slot_id, l2_bytes, old_freq, old_in_main, dict_id);
    let new_term = slot_digest_term(slot_id, l2_bytes, new_freq, new_in_main, dict_id);
    let delta = slot_digest_term_delta(
        slot_id,
        l2_bytes,
        dict_id,
        old_freq,
        old_in_main,
        new_freq,
        new_in_main,
    );
    assert_eq!(delta, old_term ^ new_term);
    if old_freq == new_freq && old_in_main == new_in_main {
        assert_eq!(delta, 0);
    }

    // XOR self-inverse guarantees admitting then rolling back / evicting
    // leaves any arbitrary prior accumulator bit-identical.
    let acc: u64 = kani::any();
    assert_eq!((acc ^ old_term) ^ delta, acc ^ new_term);
    assert_eq!((acc ^ old_term) ^ old_term, acc);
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
    if q_lossless.iter().all(|&b| b) {
        expected_promo |= PROMOTE_PRIMARY;
    }
    let split = TilePayload::Split(subs);
    let promo = payload_lossless_promotion_mask(parent, &split);
    let lossy = payload_lossy_mask(parent, &split);
    assert_eq!(promo, expected_promo);
    assert_eq!(lossy, expected_lossy);
    assert_eq!(promo & PROMOTE_PRIMARY != 0, q_lossless.iter().all(|&b| b));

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
    assert_eq!(slot.lossless_bits(), promo & PROMOTE_ALL);
    assert_eq!(
        matches!(
            slot.region_quality(CacheHitRegion::Full),
            TileQuality::Lossless
        ),
        q_lossless.iter().all(|&b| b)
    );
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
    let mut cli = deterministic_client_cache(0, client_cfg);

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
            assert_eq!(cli.state_digest(), 0);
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
    srv.evict_for_insert(l2_bytes, None);
    let idx = put.slot_id as usize;
    assert!(!srv.slots[idx].is_occupied());
    let mut slot = ServerSlot::new(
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
    slot.set_in_main(put.admit_main);
    srv.slots[idx] = slot;
    srv.used_bytes += l2_bytes;
    srv.occupied_count += 1;
    if put.admit_main {
        srv.main_queue.push_back(put.slot_id);
        srv.main_bytes += l2_bytes;
    } else {
        srv.small_queue.push_back(put.slot_id);
        srv.small_bytes += l2_bytes;
    }
    srv.state_digest ^= slot_digest_term(put.slot_id, l2_bytes, 0, put.admit_main, 0);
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
        L2Slot::Occupied(L2Entry {
            w: rect.w as u16,
            h: rect.h as u16,
            has_alpha: false,
            freq: 0,
            in_main: put.admit_main,
            dict_id: 0,
            l2_bytes,
            l1_idx: NONE_SLOT,
            payload: TilePayload::Leaf(LeafPayload::Solid([0, 1, 2, 0xFF])),
        }),
    );
    assert!(matches!(prev, L2Slot::Empty));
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
    cli.state_digest ^= slot_digest_term(put.slot_id, l2_bytes, 0, put.admit_main, 0);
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

    let mut slot = ServerSlot::new(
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
    slot.freq = freq;
    slot.set_in_main(in_main);
    srv.slots[id] = slot;
    srv.used_bytes += l2_bytes;
    srv.occupied_count += 1;

    cli.l2_slots.push(L2Slot::Occupied(L2Entry {
        w: rect.w as u16,
        h: rect.h as u16,
        has_alpha: false,
        freq,
        in_main,
        dict_id: 0,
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
    let term = slot_digest_term(slot_id, l2_bytes, freq, in_main, 0);
    srv.state_digest ^= term;
    cli.state_digest ^= term;
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(ClientTileCache::evict_l2_slot, stub_evict_l2_slot)]
#[kani::stub(ClientTileCache::trim_l1_capacity, stub_trim_l1_capacity)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
fn verify_s3fifo_small_capacity_server_client_lockstep() {
    let cfg = TileCacheConfig {
        l2_budget_bytes: if kani::any() { 300 } else { 600 },
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    let mut cli = deterministic_client_cache(0, cfg);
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

    std::mem::forget(cli);
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(ClientTileCache::evict_l2_slot, stub_evict_l2_slot)]
#[kani::stub(ClientTileCache::trim_l1_capacity, stub_trim_l1_capacity)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
fn verify_s3fifo_main_second_chance_and_ghost_lockstep() {
    let cfg = TileCacheConfig {
        l2_budget_bytes: if kani::any() { 300 } else { 600 },
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    let mut cli = deterministic_client_cache(0, cfg);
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
    let mut cli = deterministic_client_cache(0, cfg);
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
    cli.apply_header_ops(pending, &[]).unwrap();
    assert_eq!(srv.occupied_slots(), 0);
    assert_eq!(srv.used_bytes(), 0);
    assert_eq!(srv.state_digest(), 0);
    assert_lockstep_parity(&srv, &cli);
}

#[allow(dead_code)]
fn stub_undo_evict_slot_index(
    _srv: &mut ServerTileCache,
    _slot_id: u32,
    _slot: ServerSlot,
    removed_index_mask: u8,
) {
    assert_eq!(removed_index_mask, 0);
}

#[allow(dead_code)]
fn stub_undo_commit_put_index(
    _srv: &mut ServerTileCache,
    _slot_id: u32,
    _slot: ServerSlot,
    _put: &CommitPutUndo,
) {
}

#[allow(dead_code)]
fn stub_ghost_undo_moved_to_tail(_g: &mut GhostDir, _idx: u32, _old_prev: u32, _old_next: u32) {
    unreachable!("GhostDir::insert is stubbed in WAL rollback proofs")
}

#[allow(dead_code)]
fn stub_ghost_undo_inserted_from_free(_g: &mut GhostDir, _seed: u64, _idx: u32) {
    unreachable!("GhostDir::insert is stubbed in WAL rollback proofs")
}

#[allow(dead_code)]
fn stub_ghost_undo_inserted_pushed(_g: &mut GhostDir, _seed: u64, _idx: u32) {
    unreachable!("GhostDir::insert is stubbed in WAL rollback proofs")
}

#[allow(dead_code)]
fn stub_ghost_undo_replaced_head(_g: &mut GhostDir, _seed: u64, _idx: u32, _old_key: GhostKey) {
    unreachable!("GhostDir::insert is stubbed in WAL rollback proofs")
}

#[allow(dead_code)]
fn stub_ghost_undo_removed(
    _g: &mut GhostDir,
    _seed: u64,
    _idx: u32,
    _key: GhostKey,
    _old_prev: u32,
    _old_next: u32,
) {
    unreachable!("GhostDir::insert is stubbed in WAL rollback proofs")
}

/// Zero-multiply injective digest mixer used solely to avoid redundant 64x64
/// `splitmix64` bit-blasting inside the multi-step WAL rollback proofs (the
/// real `slot_digest_term` and `slot_digest_term_delta` are verified unstubbed
/// in `verify_slot_digest_term_xor_delta_and_self_inverse` and both S3-FIFO
/// server/client lockstep proofs above).
#[allow(dead_code)]
fn stub_slot_digest_term(
    slot_id: u32,
    l2_bytes: usize,
    freq: u8,
    in_main: bool,
    dict_id: u32,
) -> u64 {
    ((u64::from(slot_id) & 0xFFFF) << 40)
        ^ (((l2_bytes as u64) & 0xFFFF) << 20)
        ^ ((u64::from(dict_id) & 0xFF) << 8)
        ^ (u64::from(freq) << 1)
        ^ u64::from(in_main)
}

fn assert_server_slot_eq(a: ServerSlot, b: ServerSlot) {
    assert_eq!(
        u128::from_ne_bytes(a.primary_hash),
        u128::from_ne_bytes(b.primary_hash)
    );
    assert_eq!(a.bytes, b.bytes);
    assert_eq!(a.sub_base, b.sub_base);
    assert_eq!(a.w_minus_1, b.w_minus_1);
    assert_eq!(a.h_minus_1, b.h_minus_1);
    assert_eq!(a.lossy_quality, b.lossy_quality);
    assert_eq!(a.freq, b.freq);
    assert_eq!(a.meta_flags, b.meta_flags);
    assert_eq!(a.lossless_mask, b.lossless_mask);
}

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(ServerTileCache::undo_evict_slot_index, stub_undo_evict_slot_index)]
#[kani::stub(ServerTileCache::undo_commit_put_index, stub_undo_commit_put_index)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(GhostDir::undo_moved_to_tail, stub_ghost_undo_moved_to_tail)]
#[kani::stub(GhostDir::undo_inserted_from_free, stub_ghost_undo_inserted_from_free)]
#[kani::stub(GhostDir::undo_inserted_pushed, stub_ghost_undo_inserted_pushed)]
#[kani::stub(GhostDir::undo_replaced_head, stub_ghost_undo_replaced_head)]
#[kani::stub(GhostDir::undo_removed, stub_ghost_undo_removed)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
#[kani::stub(super::slot_digest_term, stub_slot_digest_term)]
fn verify_wal_rollback_evict_slot_and_dict_ref() {
    // Proves `WalUndoOp::EvictSlot` is an exact inverse of `evict_slot` across
    // symbolic `from_main`, `dict_id in {0, 1}` (including retired+reaped dict
    // resurrection via `restore_l2_ref`), `freq in 0..=S3FIFO_MAX_FREQ`, and
    // `bytes in {132, 150}`.
    let cfg = TileCacheConfig {
        l2_budget_bytes: 300,
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    let from_main: bool = kani::any();
    let dict_id: u32 = if kani::any() { 1 } else { 0 };
    let retired_dict: bool = dict_id == 1 && kani::any();
    srv.band_dicts.insert_for_kani(1, !retired_dict);
    srv.wal.set_committed_seq(1);
    let freq: u8 = kani::any();
    kani::assume(freq <= S3FIFO_MAX_FREQ);
    let bytes: usize = if kani::any() { 132 } else { 150 };

    let sid = srv.alloc_fresh_slot_id().unwrap();
    assert_eq!(sid, 0);
    let mut slot = ServerSlot::new(
        synthetic_hash(0),
        bytes as u32,
        NONE_SLOT,
        16,
        16,
        false,
        TileQuality::Lossless,
        0,
        0,
    );
    slot.freq = freq;
    slot.set_in_main(from_main);
    srv.slots[0] = slot;
    srv.slot_dict_ids.push(dict_id);
    if dict_id != 0 {
        srv.band_dicts.inc_l2_ref(dict_id);
    }
    srv.used_bytes = bytes;
    srv.occupied_count = 1;
    if from_main {
        srv.main_queue.push_back(sid);
        srv.main_bytes = bytes;
    } else {
        srv.small_queue.push_back(sid);
        srv.small_bytes = bytes;
    }
    srv.state_digest = slot_digest_term(sid, bytes, freq, from_main, dict_id);

    let pre_digest = srv.state_digest;
    let pre_small_bytes = srv.small_bytes;
    let pre_main_bytes = srv.main_bytes;
    let pre_dict_refs = srv.band_dicts.l2_refcount(1);
    let pre_live_dicts = srv.band_dicts.live_count();

    let mut rec = srv
        .wal
        .begin_kani_delta_frame(2, pre_digest, 1, 1, 0, std::iter::empty());
    if from_main {
        assert_eq!(srv.main_queue.pop_front(), Some(0));
        srv.main_bytes -= bytes;
    } else {
        assert_eq!(srv.small_queue.pop_front(), Some(0));
        srv.small_bytes -= bytes;
    }
    srv.evict_slot(0, !from_main, from_main, Some(&mut rec));
    assert!(!srv.slots[0].is_occupied());
    assert_eq!(srv.occupied_slots(), 0);
    assert_eq!(srv.used_bytes(), 0);
    assert_eq!(srv.state_digest(), 0);
    if retired_dict {
        assert_eq!(srv.band_dicts.live_count(), 0);
    }

    let frame = rec.into_frame_for_kani(srv.state_digest);
    srv.wal.set_committed_seq(2);
    srv.rollback_one_frame(&frame);
    std::mem::forget(frame);

    assert_eq!(srv.committed_seq(), 1);
    assert_eq!(srv.state_digest(), pre_digest);
    assert_eq!(srv.state_digest(), recompute_server_digest(&srv));
    assert_eq!(srv.used_bytes(), bytes);
    assert_eq!(srv.occupied_slots(), 1);
    assert_eq!(srv.small_bytes, pre_small_bytes);
    assert_eq!(srv.main_bytes, pre_main_bytes);
    assert_server_slot_eq(srv.slots[0], slot);
    assert_eq!(srv.slot_dict_ids[0], dict_id);
    assert_eq!(srv.band_dicts.l2_refcount(1), pre_dict_refs);
    assert_eq!(srv.band_dicts.live_count(), pre_live_dicts);
    assert!(srv.free_slots.is_empty());
    if from_main {
        assert_eq!(srv.main_queue.front(), Some(&0));
        assert!(srv.small_queue.is_empty());
    } else {
        assert_eq!(srv.small_queue.front(), Some(&0));
        assert!(srv.main_queue.is_empty());
    }
    std::mem::forget(srv);
}

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(ServerTileCache::undo_evict_slot_index, stub_undo_evict_slot_index)]
#[kani::stub(ServerTileCache::undo_commit_put_index, stub_undo_commit_put_index)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(GhostDir::undo_moved_to_tail, stub_ghost_undo_moved_to_tail)]
#[kani::stub(GhostDir::undo_inserted_from_free, stub_ghost_undo_inserted_from_free)]
#[kani::stub(GhostDir::undo_inserted_pushed, stub_ghost_undo_inserted_pushed)]
#[kani::stub(GhostDir::undo_replaced_head, stub_ghost_undo_replaced_head)]
#[kani::stub(GhostDir::undo_removed, stub_ghost_undo_removed)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
#[kani::stub(super::slot_digest_term, stub_slot_digest_term)]
fn verify_wal_rollback_commit_put_and_dict_ref() {
    // Proves `WalUndoOp::CommitPut` + `planned_put_slot_ids` / `slots` /
    // `slot_dict_ids` truncation is an exact inverse of committing a new tile
    // slot across symbolic `admit_main`, `new_dict in {0, 1}`, and `bytes`.
    let cfg = TileCacheConfig {
        l2_budget_bytes: 300,
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    srv.band_dicts.insert_active_for_kani(1);
    srv.wal.set_committed_seq(1);

    let pre_digest = srv.state_digest;
    let admit_main: bool = kani::any();
    let new_dict: u32 = if kani::any() { 1 } else { 0 };
    let need_bytes: usize = if kani::any() { 132 } else { 150 };

    let new_slot_id = srv.alloc_fresh_slot_id().unwrap();
    assert_eq!(new_slot_id, 0);
    let mut rec = srv
        .wal
        .begin_kani_delta_frame(2, pre_digest, 0, 0, 0, [new_slot_id].into_iter());

    let mut new_slot = ServerSlot::new(
        synthetic_hash(9),
        need_bytes as u32,
        NONE_SLOT,
        16,
        16,
        false,
        TileQuality::Lossless,
        0,
        0,
    );
    new_slot.set_in_main(admit_main);
    srv.slots[0] = new_slot;
    if new_dict != 0 {
        srv.slot_dict_ids.push(new_dict);
        srv.band_dicts.inc_l2_ref(new_dict);
    }
    srv.used_bytes = need_bytes;
    srv.occupied_count = 1;
    if admit_main {
        srv.main_queue.push_back(new_slot_id);
        srv.main_bytes = need_bytes;
    } else {
        srv.small_queue.push_back(new_slot_id);
        srv.small_bytes = need_bytes;
    }
    srv.state_digest ^= slot_digest_term(new_slot_id, need_bytes, 0, admit_main, new_dict);
    rec.record_commit_put(new_slot_id, admit_main, new_dict, false, None, 0, None);

    let frame = rec.into_frame_for_kani(srv.state_digest);
    srv.wal.set_committed_seq(2);
    srv.rollback_one_frame(&frame);
    std::mem::forget(frame);

    assert_eq!(srv.committed_seq(), 1);
    assert_eq!(srv.state_digest(), 0);
    assert_eq!(srv.used_bytes(), 0);
    assert_eq!(srv.occupied_slots(), 0);
    assert_eq!(srv.small_bytes, 0);
    assert_eq!(srv.main_bytes, 0);
    assert!(srv.small_queue.is_empty());
    assert!(srv.main_queue.is_empty());
    assert!(srv.slots.is_empty());
    assert!(srv.slot_dict_ids.is_empty());
    assert!(srv.free_slots.is_empty());
    assert_eq!(srv.band_dicts.l2_refcount(1), 0);
    std::mem::forget(srv);
}

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(ServerTileCache::undo_evict_slot_index, stub_undo_evict_slot_index)]
#[kani::stub(ServerTileCache::undo_commit_put_index, stub_undo_commit_put_index)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(GhostDir::undo_moved_to_tail, stub_ghost_undo_moved_to_tail)]
#[kani::stub(GhostDir::undo_inserted_from_free, stub_ghost_undo_inserted_from_free)]
#[kani::stub(GhostDir::undo_inserted_pushed, stub_ghost_undo_inserted_pushed)]
#[kani::stub(GhostDir::undo_replaced_head, stub_ghost_undo_replaced_head)]
#[kani::stub(GhostDir::undo_removed, stub_ghost_undo_removed)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
#[kani::stub(super::slot_digest_term, stub_slot_digest_term)]
fn verify_wal_rollback_freq_bump_and_skipped_put() {
    // Proves `WalUndoOp::{FreqBump, SkippedPut}` are exact inverses over
    // symbolic frequency, queue placement, `dict_id in {0, 1}`, and byte size.
    let cfg = TileCacheConfig {
        l2_budget_bytes: 300,
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    srv.band_dicts.insert_active_for_kani(1);
    srv.wal.set_committed_seq(1);

    let is_freq_bump: bool = kani::any();
    let in_main_init: bool = kani::any();
    let freq0: u8 = kani::any();
    kani::assume(freq0 < S3FIFO_MAX_FREQ);
    let dict_id: u32 = if kani::any() { 1 } else { 0 };
    let bytes: usize = if kani::any() { 132 } else { 150 };

    let sid = srv.alloc_fresh_slot_id().unwrap();
    assert_eq!(sid, 0);
    let mut slot = ServerSlot::new(
        synthetic_hash(0),
        bytes as u32,
        NONE_SLOT,
        16,
        16,
        false,
        TileQuality::Lossless,
        0,
        0,
    );
    slot.freq = freq0;
    slot.set_in_main(in_main_init);
    srv.slots[0] = slot;
    srv.slot_dict_ids.push(dict_id);
    if dict_id != 0 {
        srv.band_dicts.inc_l2_ref(dict_id);
    }
    srv.used_bytes = bytes;
    srv.occupied_count = 1;
    if in_main_init {
        srv.main_queue.push_back(0);
        srv.main_bytes = bytes;
    } else {
        srv.small_queue.push_back(0);
        srv.small_bytes = bytes;
    }
    srv.state_digest = slot_digest_term(0, bytes, freq0, in_main_init, dict_id);

    let pre_digest = srv.state_digest;
    let pre_small_bytes = srv.small_bytes;
    let pre_main_bytes = srv.main_bytes;
    let mut rec = srv
        .wal
        .begin_kani_delta_frame(2, pre_digest, 1, 1, 0, std::iter::empty());

    if is_freq_bump {
        let new_f = freq0 + 1;
        srv.slots[0].freq = new_f;
        srv.state_digest ^= slot_digest_term(0, bytes, freq0, in_main_init, dict_id)
            ^ slot_digest_term(0, bytes, new_f, in_main_init, dict_id);
        rec.record_freq_bump(0);
    } else {
        srv.free_slots.push(1);
        rec.record_skipped_put(1);
    }

    let frame = rec.into_frame_for_kani(srv.state_digest);
    srv.wal.set_committed_seq(2);
    srv.rollback_one_frame(&frame);
    std::mem::forget(frame);

    assert_eq!(srv.committed_seq(), 1);
    assert_eq!(srv.state_digest(), pre_digest);
    assert_eq!(srv.state_digest(), recompute_server_digest(&srv));
    assert_server_slot_eq(srv.slots[0], slot);
    assert_eq!(srv.small_bytes, pre_small_bytes);
    assert_eq!(srv.main_bytes, pre_main_bytes);
    assert!(srv.free_slots.is_empty());
    if in_main_init {
        assert_eq!(srv.main_queue.front(), Some(&0));
        assert!(srv.small_queue.is_empty());
    } else {
        assert_eq!(srv.small_queue.front(), Some(&0));
        assert!(srv.main_queue.is_empty());
    }
    std::mem::forget(srv);
}

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ServerTileCache::remove_index_if_matches, stub_remove_index_if_matches)]
#[kani::stub(ServerTileCache::undo_evict_slot_index, stub_undo_evict_slot_index)]
#[kani::stub(ServerTileCache::undo_commit_put_index, stub_undo_commit_put_index)]
#[kani::stub(GhostDir::insert, stub_ghost_insert)]
#[kani::stub(GhostDir::undo_moved_to_tail, stub_ghost_undo_moved_to_tail)]
#[kani::stub(GhostDir::undo_inserted_from_free, stub_ghost_undo_inserted_from_free)]
#[kani::stub(GhostDir::undo_inserted_pushed, stub_ghost_undo_inserted_pushed)]
#[kani::stub(GhostDir::undo_replaced_head, stub_ghost_undo_replaced_head)]
#[kani::stub(GhostDir::undo_removed, stub_ghost_undo_removed)]
#[kani::stub(super::hash_tile_meta, stub_hash_tile_meta)]
#[kani::stub(super::slot_digest_term, stub_slot_digest_term)]
fn verify_wal_rollback_small_to_main_and_main_reinsert() {
    // Proves `WalUndoOp::{SmallToMain, MainReinsert}` are exact inverses over
    // symbolic frequency `1..=S3FIFO_MAX_FREQ`, `dict_id in {0, 1}`, and slot
    // byte size, preserving `state_digest`, queues, and byte counters.
    let cfg = TileCacheConfig {
        l2_budget_bytes: 300,
        max_slots: 2,
    };
    let mut srv = deterministic_server_cache(cfg);
    srv.band_dicts.insert_active_for_kani(1);
    srv.wal.set_committed_seq(1);

    let is_small_to_main: bool = kani::any();
    let in_main_init = !is_small_to_main;
    let freq0: u8 = kani::any();
    kani::assume((1..=S3FIFO_MAX_FREQ).contains(&freq0));
    let dict_id: u32 = if kani::any() { 1 } else { 0 };
    let bytes: usize = if kani::any() { 132 } else { 150 };

    let sid = srv.alloc_fresh_slot_id().unwrap();
    assert_eq!(sid, 0);
    let mut slot = ServerSlot::new(
        synthetic_hash(0),
        bytes as u32,
        NONE_SLOT,
        16,
        16,
        false,
        TileQuality::Lossless,
        0,
        0,
    );
    slot.freq = freq0;
    slot.set_in_main(in_main_init);
    srv.slots[0] = slot;
    srv.slot_dict_ids.push(dict_id);
    if dict_id != 0 {
        srv.band_dicts.inc_l2_ref(dict_id);
    }
    srv.used_bytes = bytes;
    srv.occupied_count = 1;
    if in_main_init {
        srv.main_queue.push_back(0);
        srv.main_bytes = bytes;
    } else {
        srv.small_queue.push_back(0);
        srv.small_bytes = bytes;
    }
    srv.state_digest = slot_digest_term(0, bytes, freq0, in_main_init, dict_id);

    let pre_digest = srv.state_digest;
    let pre_small_bytes = srv.small_bytes;
    let pre_main_bytes = srv.main_bytes;
    let mut rec = srv
        .wal
        .begin_kani_delta_frame(2, pre_digest, 1, 1, 0, std::iter::empty());

    if is_small_to_main {
        assert_eq!(srv.small_queue.pop_front(), Some(0));
        srv.small_bytes -= bytes;
        srv.slots[0].freq = 0;
        srv.slots[0].set_in_main(true);
        srv.main_queue.push_back(0);
        srv.main_bytes += bytes;
        srv.state_digest ^= slot_digest_term(0, bytes, freq0, false, dict_id)
            ^ slot_digest_term(0, bytes, 0, true, dict_id);
        rec.record_small_to_main(0, freq0);
    } else {
        assert_eq!(srv.main_queue.pop_front(), Some(0));
        let new_f = freq0 - 1;
        srv.slots[0].freq = new_f;
        srv.main_queue.push_back(0);
        srv.state_digest ^= slot_digest_term(0, bytes, freq0, true, dict_id)
            ^ slot_digest_term(0, bytes, new_f, true, dict_id);
        rec.record_main_reinsert(0);
    }

    let frame = rec.into_frame_for_kani(srv.state_digest);
    srv.wal.set_committed_seq(2);
    srv.rollback_one_frame(&frame);
    std::mem::forget(frame);

    assert_eq!(srv.committed_seq(), 1);
    assert_eq!(srv.state_digest(), pre_digest);
    assert_eq!(srv.state_digest(), recompute_server_digest(&srv));
    assert_server_slot_eq(srv.slots[0], slot);
    assert_eq!(srv.small_bytes, pre_small_bytes);
    assert_eq!(srv.main_bytes, pre_main_bytes);
    assert!(srv.free_slots.is_empty());
    if in_main_init {
        assert_eq!(srv.main_queue.front(), Some(&0));
        assert!(srv.small_queue.is_empty());
    } else {
        assert_eq!(srv.small_queue.front(), Some(&0));
        assert!(srv.main_queue.is_empty());
    }
    std::mem::forget(srv);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_wal_ring_cold_fill_and_delta_resume() {
    let mut wal = ServerTileCacheWal::with_kani_capacity(2);
    let d1: u64 = kani::any();
    let d2: u64 = kani::any();
    let d3: u64 = kani::any();

    wal.record_cold_fill_frame(1, d1);
    assert_eq!(wal.committed_seq(), 1);
    assert_eq!(wal.frame_count(), 1);
    assert_eq!(wal.expected_resume_digest_at(1, d1), Some(d1));
    assert_eq!(wal.frames_to_rollback_to(0), Some(1));

    let rec2 = wal.begin_delta_frame(2, d1, 0, 0, 0, std::iter::empty());
    wal.finish_delta_frame(rec2, d2);
    assert_eq!(wal.frame_count(), 2);
    assert_eq!(wal.expected_resume_digest_at(1, d2), Some(d1));
    assert_eq!(wal.frames_to_rollback_to(1), Some(1));

    let rec3 = wal.begin_delta_frame(3, d2, 0, 0, 0, std::iter::empty());
    wal.finish_delta_frame(rec3, d3);
    assert_eq!(wal.frame_count(), 2);
    assert_eq!(wal.committed_seq(), 3);
    assert_eq!(wal.expected_resume_digest_at(3, d3), Some(d3));
    assert_eq!(wal.expected_resume_digest_at(2, d3), Some(d2));
    assert_eq!(wal.expected_resume_digest_at(1, d3), Some(d1));
    assert_eq!(wal.frames_to_rollback_to(2), Some(1));
    assert_eq!(wal.frames_to_rollback_to(1), Some(2));
    assert_eq!(wal.frames_to_rollback_to(0), None);
    std::mem::forget(wal);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_wal_ring_barrier_invalidates_prior_rollback() {
    let mut wal = ServerTileCacheWal::with_kani_capacity(2);
    let d1: u64 = kani::any();
    let d2: u64 = kani::any();
    let d3: u64 = kani::any();

    wal.record_cold_fill_frame(1, d1);
    wal.record_barrier_frame(2, d2);
    assert_eq!(wal.frame_count(), 0);
    assert_eq!(wal.expected_resume_digest_at(1, d2), None);
    assert_eq!(wal.frames_to_rollback_to(1), None);
    assert_eq!(wal.expected_digest_at(1, d2), Some(d1));

    let rec3 = wal.begin_delta_frame(3, d2, 0, 0, 0, std::iter::empty());
    wal.finish_delta_frame(rec3, d3);
    assert_eq!(wal.frame_count(), 1);
    assert_eq!(wal.expected_resume_digest_at(3, d3), Some(d3));
    assert_eq!(wal.expected_resume_digest_at(2, d3), Some(d2));
    assert_eq!(wal.expected_resume_digest_at(1, d3), None);
    assert_eq!(wal.frames_to_rollback_to(2), Some(1));
    assert_eq!(wal.frames_to_rollback_to(1), None);
    std::mem::forget(wal);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_wal_ring_prune_through_preserves_acked_resume() {
    let mut wal = ServerTileCacheWal::with_kani_capacity(2);
    let d1: u64 = kani::any();
    let d2: u64 = kani::any();
    let d3: u64 = kani::any();

    wal.record_cold_fill_frame(1, d1);
    let rec2 = wal.begin_delta_frame(2, d1, 0, 0, 0, std::iter::empty());
    wal.finish_delta_frame(rec2, d2);
    let rec3 = wal.begin_delta_frame(3, d2, 0, 0, 0, std::iter::empty());
    wal.finish_delta_frame(rec3, d3);

    let acked: u64 = kani::any();
    kani::assume(acked <= 3);
    let expected_before = wal.expected_resume_digest_at(acked, d3);
    wal.prune_through(acked);
    assert!(wal.frame_count() <= 2);
    if acked >= 1 && expected_before.is_some() {
        assert_eq!(wal.expected_resume_digest_at(acked, d3), expected_before);
    }
    if acked == 3 {
        assert_eq!(wal.frame_count(), 0);
    }
    std::mem::forget(wal);
}

fn assert_l1_free_list_and_lru_invariants(cli: &ClientTileCache) {
    let n_l1 = cli.l1_entries.len();
    assert!(cli.l1_used_bytes <= cli.configured_l1_bytes);

    // 1. `l1_free_list` has zero duplicates, all indices in bounds and `!occupied`.
    for i in 0..cli.l1_free_list.len() {
        let idx = cli.l1_free_list[i] as usize;
        assert!(idx < n_l1);
        assert!(!cli.l1_entries[idx].occupied);
        for j in (i + 1)..cli.l1_free_list.len() {
            assert_ne!(cli.l1_free_list[i], cli.l1_free_list[j]);
        }
    }

    // 2. Partition invariant: every L1 slot is either occupied OR on
    // `l1_free_list`, with exact count, byte sum, and unique L2 backlink.
    let mut occ_count = 0usize;
    let mut occ_bytes = 0usize;
    for (idx, entry) in cli.l1_entries.iter().enumerate() {
        let in_free = cli.l1_free_list.iter().any(|&f| f as usize == idx);
        assert_ne!(entry.occupied, in_free);
        if entry.occupied {
            occ_count += 1;
            occ_bytes += entry.byte_len();
            assert_ne!(entry.l2_slot, NONE_SLOT);
            let L2Slot::Occupied(l2) = &cli.l2_slots[entry.l2_slot as usize] else {
                panic!("occupied L1Entry points to non-occupied L2Slot");
            };
            assert_eq!(l2.l1_idx as usize, idx);
        }
    }
    assert_eq!(cli.l1_occupied_count, occ_count);
    assert_eq!(cli.l1_used_bytes, occ_bytes);

    // 3. No two occupied L2 slots share the same `l1_idx`.
    let l1_0 = match &cli.l2_slots[0] {
        L2Slot::Occupied(e) => e.l1_idx,
        _ => NONE_SLOT,
    };
    let l1_1 = match &cli.l2_slots[1] {
        L2Slot::Occupied(e) => e.l1_idx,
        _ => NONE_SLOT,
    };
    if l1_0 != NONE_SLOT && l1_1 != NONE_SLOT {
        assert_ne!(l1_0, l1_1);
    }
}

fn seed_two_l2_client_cache(l1_budget: usize) -> ClientTileCache {
    let cfg = TileCacheConfig {
        l2_budget_bytes: 1024,
        max_slots: 2,
    };
    let mut cli = deterministic_client_cache(l1_budget, cfg);
    cli.l1_entries = Vec::with_capacity(2);
    cli.l1_free_list = Vec::with_capacity(2);
    for id in 0..2usize {
        cli.l2_slots.push(L2Slot::Occupied(L2Entry {
            w: 4,
            h: 4,
            has_alpha: false,
            freq: 0,
            in_main: false,
            dict_id: 0,
            l2_bytes: 132,
            l1_idx: NONE_SLOT,
            payload: TilePayload::Leaf(LeafPayload::Solid([id as u8, 0, 0, 0xFF])),
        }));
    }
    cli.l2_occupied_count = 2;
    cli.l2_used_bytes = 264;
    cli
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ClientTileCache::trim_l1_capacity, stub_trim_l1_capacity)]
fn verify_l1_free_list_promote_rollback_and_evict_invariants() {
    // Proves the L1 free-list partition invariant across symbolic L1 budgets (`0`, `64` = 1 tile, `128` = 2
    // tiles), Step-2 decode-error rollback (`finalize_step2_promotions`),
    // budget-driven LRU eviction, `l1_touch_and_pin`, and `l1_evict_entry`.
    let l1_budget: usize = match kani::any::<u8>() % 3 {
        0 => 0,
        1 => 64,
        _ => 128,
    };
    let mut cli = seed_two_l2_client_cache(l1_budget);

    if let Some(seed_l1) = cli.l1_alloc_for_promote(0, 4, 4) {
        cli.l1_entries[seed_l1 as usize].occupied = true;
        let job = L1PromoteJob {
            tile_idx: 0,
            l2_slot: 0,
            l1_idx: seed_l1,
            slot_w: 4,
            slot_h: 4,
            src_x: 0,
            src_y: 0,
        };
        cli.finalize_step2_promotions(&[job]);
    }

    if kani::any() {
        cli.l1_gen += 1;
    }
    let target_l2: u32 = if kani::any() { 0 } else { 1 };
    let existing_l1 = match &cli.l2_slots[target_l2 as usize] {
        L2Slot::Occupied(e) => e.l1_idx,
        _ => unreachable!(),
    };
    if existing_l1 != NONE_SLOT {
        if kani::any() {
            cli.l1_touch_and_pin(existing_l1);
        } else {
            cli.l1_evict_entry(existing_l1);
        }
    } else if let Some(new_l1) = cli.l1_alloc_for_promote(target_l2, 4, 4) {
        if kani::any() {
            cli.l1_entries[new_l1 as usize].occupied = true;
        } else {
            cli.l1_entries[new_l1 as usize].w = 0;
            cli.l1_entries[new_l1 as usize].h = 0;
        }
        let job = L1PromoteJob {
            tile_idx: 0,
            l2_slot: target_l2,
            l1_idx: new_l1,
            slot_w: 4,
            slot_h: 4,
            src_x: 0,
            src_y: 0,
        };
        cli.finalize_step2_promotions(&[job]);
    }
    assert_l1_free_list_and_lru_invariants(&cli);
    let _ = L1Entry::empty();
    std::mem::forget(cli);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
#[kani::stub(ClientTileCache::trim_l1_capacity, stub_trim_l1_capacity)]
fn verify_l1_free_list_reuse_after_evict_no_duplicates() {
    // Explicitly evicts an occupied L1 slot onto `l1_free_list`, then runs a
    // symbolic promotion (either succeeding or rolling back on decode error),
    // proving `l1_free_list` reuses the freed index with zero duplicates.
    let mut cli = seed_two_l2_client_cache(128);
    let seed_l1 = cli.l1_alloc_for_promote(0, 4, 4).unwrap();
    cli.l1_entries[seed_l1 as usize].occupied = true;
    cli.finalize_step2_promotions(&[L1PromoteJob {
        tile_idx: 0,
        l2_slot: 0,
        l1_idx: seed_l1,
        slot_w: 4,
        slot_h: 4,
        src_x: 0,
        src_y: 0,
    }]);
    cli.l1_evict_entry(seed_l1);
    assert!(cli.l1_free_list.len() == 1 && cli.l1_free_list[0] == seed_l1);

    let target_l2: u32 = if kani::any() { 0 } else { 1 };
    let reused_l1 = cli.l1_alloc_for_promote(target_l2, 4, 4).unwrap();
    assert_eq!(reused_l1, seed_l1);
    let decode_ok: bool = kani::any();
    if decode_ok {
        cli.l1_entries[reused_l1 as usize].occupied = true;
    } else {
        cli.l1_entries[reused_l1 as usize].w = 0;
        cli.l1_entries[reused_l1 as usize].h = 0;
    }
    cli.finalize_step2_promotions(&[L1PromoteJob {
        tile_idx: 0,
        l2_slot: target_l2,
        l1_idx: reused_l1,
        slot_w: 4,
        slot_h: 4,
        src_x: 0,
        src_y: 0,
    }]);
    assert_l1_free_list_and_lru_invariants(&cli);
    assert_eq!(cli.l1_free_list.is_empty(), decode_ok);
    std::mem::forget(cli);
}

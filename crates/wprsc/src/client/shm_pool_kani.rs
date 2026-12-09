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

//! Kani bounded model-checking proofs for `wl_shm_pool` slot allocation,
//! free-list coalescing, page-aligned hole-punch reclamation, and disjoint
//! slice projection.

use std::time::Duration;
use std::time::Instant;

use super::FreeList;
use super::FreelistEntry;
use super::MAX_POOL_LEN;
use super::MIN_RECLAIM_HOLE_BYTES;
use super::RECLAIM_CHUNK_BYTES;
use super::SLOT_ALIGN;
use super::clip_reclaimed;
use super::disjoint_subranges;
use super::page_aligned_interior;

#[allow(dead_code)]
fn stub_instant_now() -> Instant {
    // SAFETY: On Unix, `std::time::Instant` wraps a `Timespec { tv_sec: i64,
    // tv_nsec: Nanoseconds(u32) }` where `(0, 0)` is a valid timestamp.
    unsafe { std::mem::zeroed() }
}

fn any_page_size() -> usize {
    match kani::any::<u8>() % 3 {
        0 => 4096,
        1 => 16_384,
        _ => 65_536,
    }
}

#[allow(dead_code)]
fn stub_instant_saturating_duration_since(_this: &Instant, _earlier: Instant) -> Duration {
    Duration::ZERO
}

#[allow(dead_code)]
fn stub_page_aligned_interior(
    offset: usize,
    len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    assert!(page_size.is_power_of_two());
    let mask = page_size - 1;
    let start = offset.checked_add(mask)? & !mask;
    let end = offset.checked_add(len)? & !mask;
    (start < end).then_some((start, end))
}

#[allow(dead_code)]
fn stub_next_unreclaimed_chunk(
    entry: &FreelistEntry,
    page_size: usize,
    chunk_bytes: usize,
) -> Option<(usize, usize)> {
    let (p_start, p_end) = stub_page_aligned_interior(entry.offset, entry.len, page_size)?;
    let chunk = (chunk_bytes & !(page_size - 1)).max(page_size);
    match entry.reclaimed {
        None => Some((p_start, p_start.saturating_add(chunk).min(p_end))),
        Some((r_start, r_end)) => {
            if p_start < r_start {
                let c_start = r_start.saturating_sub(chunk).max(p_start);
                Some((c_start, r_start))
            } else if r_end < p_end {
                let c_end = r_end.saturating_add(chunk).min(p_end);
                Some((r_end, c_end))
            } else {
                None
            }
        },
    }
}

fn check_live_slot(slot: Option<(usize, usize)>, pool_len: usize) -> (usize, usize) {
    let Some((off, len)) = slot else {
        return (0, 0);
    };
    assert!(len > 0 && (len & (SLOT_ALIGN - 1)) == 0);
    assert!((off & (SLOT_ALIGN - 1)) == 0);
    let end = off.checked_add(len).expect("live slot end overflow");
    assert!(end <= pool_len);
    (1, len)
}

fn check_live_pair_disjoint(a: Option<(usize, usize)>, b: Option<(usize, usize)>) {
    if let (Some((o1, l1)), Some((o2, l2))) = (a, b) {
        assert!(o1 + l1 <= o2 || o2 + l2 <= o1);
    }
}

fn check_range_disjoint_from_slot(start: usize, end: usize, slot: Option<(usize, usize)>) {
    if let Some((lo, ll)) = slot {
        assert!(end <= lo || lo + ll <= start);
    }
}

fn check_chunk_page_disjoint_from_slot(
    cs: usize,
    ce: usize,
    page_size: usize,
    slot: Option<(usize, usize)>,
) {
    if let Some((lo, ll)) = slot {
        let live_page_start = lo & !(page_size - 1);
        let live_page_end = (lo + ll + page_size - 1) & !(page_size - 1);
        assert!(ce <= live_page_start || live_page_end <= cs);
    }
}

fn assert_freelist_invariants(fl: &FreeList, live: &[Option<(usize, usize)>; 3]) {
    let ps = fl.page_size;

    // Live slots are strictly in-bounds, 64B-aligned, non-empty, and pairwise
    // disjoint (unrolled over the 3 fixed slots to avoid nested symbolic loops).
    let (c0, b0) = check_live_slot(live[0], fl.pool_len);
    let (c1, b1) = check_live_slot(live[1], fl.pool_len);
    let (c2, b2) = check_live_slot(live[2], fl.pool_len);
    assert_eq!(fl.live_slots, c0 + c1 + c2);
    let live_bytes = b0 + b1 + b2;
    check_live_pair_disjoint(live[0], live[1]);
    check_live_pair_disjoint(live[0], live[2]);
    check_live_pair_disjoint(live[1], live[2]);

    // Free-list entries are sorted, non-empty, maximally coalesced, strictly
    // in-bounds, disjoint from all live slots, and their `reclaimed` ranges
    // stay strictly page-aligned and interior to the entry.
    let mut free_bytes = 0usize;
    let mut prev_end: Option<usize> = None;
    for entry in &fl.entries {
        assert!(entry.len > 0);
        let end = entry
            .offset
            .checked_add(entry.len)
            .expect("free entry end overflow");
        assert!(end <= fl.pool_len);
        if let Some(pe) = prev_end {
            // Strictly greater than `pe` proves sorted, non-overlapping, AND
            // maximally coalesced (no adjacent unmerged free entries).
            assert!(entry.offset > pe);
        }
        prev_end = Some(end);
        free_bytes += entry.len;

        check_range_disjoint_from_slot(entry.offset, end, live[0]);
        check_range_disjoint_from_slot(entry.offset, end, live[1]);
        check_range_disjoint_from_slot(entry.offset, end, live[2]);

        if let Some((rs, re)) = entry.reclaimed {
            assert!(rs < re);
            assert!((rs & (ps - 1)) == 0);
            assert!((re & (ps - 1)) == 0);
            assert!(rs >= entry.offset && re <= end);
        }
    }

    // Exact byte accounting conservation across pool growth, alloc, and free.
    assert_eq!(live_bytes + free_bytes, fl.pool_len);
}

#[kani::proof]
fn verify_page_aligned_interior_and_align_slot_len() {
    let offset: usize = kani::any();
    let len: usize = kani::any();
    let page_size = any_page_size();

    let actual = page_aligned_interior(offset, len, page_size);
    // Formally prove the division-free bitmask stub used in multi-step
    // `FreeList` harnesses is 100% equivalent across the full `usize` domain.
    assert_eq!(actual, stub_page_aligned_interior(offset, len, page_size));
    match actual {
        Some((start, end)) => {
            assert!(start < end);
            assert!(start.is_multiple_of(page_size));
            assert!(end.is_multiple_of(page_size));
            assert!(start >= offset);
            let region_end = offset.checked_add(len).unwrap();
            assert!(end <= region_end);
            assert!(start - offset < page_size);
            assert!(region_end - end < page_size);
        },
        None => {
            if let Some(region_end) = offset.checked_add(len)
                && let Some(aligned_start) = offset.checked_next_multiple_of(page_size)
            {
                assert!(aligned_start >= (region_end & !(page_size - 1)));
            }
        },
    }

    let r_start: usize = kani::any();
    let r_end: usize = kani::any();
    if let Some((cs, ce)) = clip_reclaimed(Some((r_start, r_end)), offset, len, page_size) {
        let (ps, pe) = page_aligned_interior(offset, len, page_size).unwrap();
        assert!(cs >= ps && ce <= pe && cs < ce);
        assert!(cs >= r_start && ce <= r_end);
    }

    // Also prove the division-free bitmask `next_unreclaimed_chunk` stub is
    // 100% identical to `FreelistEntry::next_unreclaimed_chunk` for all
    // power-of-two page sizes and symbolic `chunk_bytes`.
    let entry = FreelistEntry {
        offset,
        len,
        last_freed_at: None,
        reclaimed: if kani::any() {
            Some((r_start, r_end))
        } else {
            None
        },
    };
    let chunk_bytes: usize = kani::any();
    assert_eq!(
        entry.next_unreclaimed_chunk(page_size, chunk_bytes),
        stub_next_unreclaimed_chunk(&entry, page_size, chunk_bytes)
    );

    let req: usize = kani::any();
    match FreeList::align_slot_len(req) {
        Some(aligned) => {
            assert!(req > 0);
            assert!(aligned.is_multiple_of(SLOT_ALIGN));
            assert!(aligned >= req);
            assert!(aligned - req < SLOT_ALIGN);
            assert!(aligned <= MAX_POOL_LEN);
        },
        None => {
            assert!(req == 0 || req > MAX_POOL_LEN - (SLOT_ALIGN - 1));
        },
    }
}

#[allow(dead_code)]
unsafe fn stub_realloc_nonnull(
    _ptr: std::ptr::NonNull<u8>,
    _layout: std::alloc::Layout,
    _new_size: usize,
) -> *mut u8 {
    unreachable!("pre-allocated Vec must not reallocate")
}

fn any_slot_len(allow_reclaimable: bool) -> usize {
    if allow_reclaimable && kani::any() {
        MIN_RECLAIM_HOLE_BYTES + SLOT_ALIGN
    } else if kani::any() {
        4096 + SLOT_ALIGN
    } else {
        SLOT_ALIGN
    }
}

fn build_symbolic_two_entry_freelist(
    page_size: usize,
    now: Instant,
) -> (FreeList, [Option<(usize, usize)>; 3]) {
    // Construct an arbitrary valid 2-entry `FreeList` with up to 3 live slots
    // occupying the gaps: `[live0?][e0][live1][e1][live2?]`.
    let l0_len: usize = if kani::any() { SLOT_ALIGN } else { 0 };
    let e0_len = any_slot_len(true);
    let l1_len = any_slot_len(false);
    let e1_len = any_slot_len(true);
    let l2_len: usize = if kani::any() { SLOT_ALIGN } else { 0 };

    let e0_off = l0_len;
    let l1_off = e0_off + e0_len;
    let e1_off = l1_off + l1_len;
    let l2_off = e1_off + e1_len;
    let pool_len = l2_off + l2_len;

    let live = [
        (l0_len > 0).then_some((0, l0_len)),
        Some((l1_off, l1_len)),
        (l2_len > 0).then_some((l2_off, l2_len)),
    ];
    let live_slots = usize::from(l0_len > 0) + 1 + usize::from(l2_len > 0);

    let e0_reclaimed = if kani::any() {
        stub_page_aligned_interior(e0_off, e0_len, page_size)
    } else {
        None
    };
    let e1_reclaimed = if kani::any() {
        stub_page_aligned_interior(e1_off, e1_len, page_size)
    } else {
        None
    };

    let mut entries = Vec::with_capacity(3);
    entries.push(FreelistEntry {
        offset: e0_off,
        len: e0_len,
        last_freed_at: Some(now),
        reclaimed: e0_reclaimed,
    });
    entries.push(FreelistEntry {
        offset: e1_off,
        len: e1_len,
        last_freed_at: Some(now),
        reclaimed: e1_reclaimed,
    });

    let fl = FreeList {
        entries,
        pool_len,
        page_size,
        punch_hole_supported: true,
        live_slots,
        last_all_freed_at: None,
        reclaim_wake_armed: false,
        reclaim_notifier: None,
    };
    (fl, live)
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(
    std::time::Instant::saturating_duration_since,
    stub_instant_saturating_duration_since
)]
#[kani::stub(page_aligned_interior, stub_page_aligned_interior)]
#[kani::stub(FreelistEntry::next_unreclaimed_chunk, stub_next_unreclaimed_chunk)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_freelist_alloc_and_growth_invariants() {
    let page_size = 4096usize;
    let now = Instant::now();
    let (mut fl, mut live) = build_symbolic_two_entry_freelist(page_size, now);
    // Keep `live[0]` empty so we can record the newly allocated slot.
    kani::assume(live[0].is_none());

    let size = match kani::any::<u8>() & 3 {
        0 => SLOT_ALIGN,
        1 => 4096 + SLOT_ALIGN,
        2 => MIN_RECLAIM_HOLE_BYTES + SLOT_ALIGN,
        _ => MIN_RECLAIM_HOLE_BYTES * 2,
    };
    let off = if let Some(off) = fl.alloc_from_existing(size) {
        off
    } else {
        let (off, target, pop_tail) = fl.plan_growth(fl.pool_len, size).unwrap();
        fl.commit_growth(off, size, target, pop_tail);
        off
    };
    live[0] = Some((off, size));
    assert_freelist_invariants(&fl, &live);
    std::mem::forget(fl);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(
    std::time::Instant::saturating_duration_since,
    stub_instant_saturating_duration_since
)]
#[kani::stub(page_aligned_interior, stub_page_aligned_interior)]
#[kani::stub(FreelistEntry::next_unreclaimed_chunk, stub_next_unreclaimed_chunk)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_freelist_free_coalesce_all_four_cases() {
    let page_size = 4096usize;
    let now = Instant::now();
    // Arbitrary valid layout `[e0][l_left?][freed][l_right?][e1]` exercising
    // all 4 coalescing cases `(merge_left, merge_right)` in one inductive step:
    // - `(false, false)`: both `l_left > 0` and `l_right > 0` (new middle entry)
    // - `(true, false)`:  `l_left == 0, l_right > 0` (extend `e0` right)
    // - `(false, true)`:  `l_left > 0, l_right == 0` (extend `e1` left)
    // - `(true, true)`:   `l_left == 0, l_right == 0` (merge `e0 + freed + e1`)
    let e0_len = any_slot_len(true);
    let l_left_len: usize = if kani::any() { 4096 + SLOT_ALIGN } else { 0 };
    let freed_len = any_slot_len(true);
    let l_right_len: usize = if kani::any() { SLOT_ALIGN } else { 0 };
    let e1_len = any_slot_len(true);

    let l_left_off = e0_len;
    let freed_off = l_left_off + l_left_len;
    let l_right_off = freed_off + freed_len;
    let e1_off = l_right_off + l_right_len;
    let pool_len = e1_off + e1_len;

    let mut entries = Vec::with_capacity(3);
    entries.push(FreelistEntry {
        offset: 0,
        len: e0_len,
        last_freed_at: Some(now),
        reclaimed: if kani::any() {
            stub_page_aligned_interior(0, e0_len, page_size)
        } else {
            None
        },
    });
    entries.push(FreelistEntry {
        offset: e1_off,
        len: e1_len,
        last_freed_at: Some(now),
        reclaimed: if kani::any() {
            stub_page_aligned_interior(e1_off, e1_len, page_size)
        } else {
            None
        },
    });

    let mut live = [
        (l_left_len > 0).then_some((l_left_off, l_left_len)),
        Some((freed_off, freed_len)),
        (l_right_len > 0).then_some((l_right_off, l_right_len)),
    ];
    let live_slots = usize::from(l_left_len > 0) + 1 + usize::from(l_right_len > 0);
    let mut fl = FreeList {
        entries,
        pool_len,
        page_size,
        punch_hole_supported: true,
        live_slots,
        last_all_freed_at: None,
        reclaim_wake_armed: false,
        reclaim_notifier: None,
    };

    let (off, len) = live[1].take().unwrap();
    _ = fl.free(off, len, now);
    assert_freelist_invariants(&fl, &live);
    let expected_entries = match (l_left_len == 0, l_right_len == 0) {
        (true, true) => 1,
        (true, false) | (false, true) => 2,
        (false, false) => 3,
    };
    assert_eq!(fl.entries.len(), expected_entries);
    std::mem::forget(fl);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(
    std::time::Instant::saturating_duration_since,
    stub_instant_saturating_duration_since
)]
#[kani::stub(page_aligned_interior, stub_page_aligned_interior)]
#[kani::stub(FreelistEntry::next_unreclaimed_chunk, stub_next_unreclaimed_chunk)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_freelist_reclaim_never_punches_live_pages() {
    let page_size = 4096usize;
    let now = Instant::now();
    let (mut fl, live) = build_symbolic_two_entry_freelist(page_size, now);

    // Run `plan_reclaim_chunk` + `record_reclaimed`: the planned hole-punch
    // range must be strictly page-aligned, strictly inside a free region,
    // never touch or share an OS page with ANY live slot, and preserve all
    // free-list invariants.
    if let Some((cs, ce)) = fl.plan_reclaim_chunk(now, Duration::ZERO, RECLAIM_CHUNK_BYTES) {
        assert!(cs < ce && (cs & (page_size - 1)) == 0 && (ce & (page_size - 1)) == 0);
        check_chunk_page_disjoint_from_slot(cs, ce, page_size, live[0]);
        check_chunk_page_disjoint_from_slot(cs, ce, page_size, live[1]);
        check_chunk_page_disjoint_from_slot(cs, ce, page_size, live[2]);
        fl.record_reclaimed(cs, ce);
        assert_freelist_invariants(&fl, &live);
    }
    std::mem::forget(fl);
}

#[kani::proof]
fn verify_disjoint_subranges_bounds_and_non_overlap() {
    let mut buf = [0u8; 32];
    let buf_len: usize = kani::any();
    kani::assume(buf_len <= buf.len());
    let src_off: usize = kani::any();
    let src_len: usize = kani::any();
    let dst_off: usize = kani::any();
    let dst_len: usize = kani::any();

    let src_end = src_off.checked_add(src_len);
    let dst_end = dst_off.checked_add(dst_len);
    let expected_ok = match (src_end, dst_end) {
        (Some(se), Some(de)) => se <= buf_len && de <= buf_len && (se <= dst_off || de <= src_off),
        _ => false,
    };

    match disjoint_subranges(&mut buf[..buf_len], src_off, src_len, dst_off, dst_len) {
        Some((src, dst)) => {
            assert!(expected_ok);
            assert_eq!(src.len(), src_len);
            assert_eq!(dst.len(), dst_len);
        },
        None => {
            assert!(!expected_ok);
        },
    }
}

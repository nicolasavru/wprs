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
//! free-list coalescing, multi-page-size hole-punch reclamation (`4K`/`16K`/`64K`),
//! `RawPool::resize` / `plan_growth` non-truncation and bounds invariants, and
//! disjoint slice projection.

use std::time::Duration;
use std::time::Instant;

use super::FreeList;
use super::FreelistEntry;
use super::MAX_POOL_LEN;
use super::MIN_RECLAIM_HOLE_BYTES;
use super::RECLAIM_CHUNK_BYTES;
use super::SLOT_ALIGN;
use super::check_disjoint_ranges;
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

    let (c0, b0) = check_live_slot(live[0], fl.pool_len);
    let (c1, b1) = check_live_slot(live[1], fl.pool_len);
    let (c2, b2) = check_live_slot(live[2], fl.pool_len);
    assert_eq!(fl.live_slots, c0 + c1 + c2);
    let live_bytes = b0 + b1 + b2;
    check_live_pair_disjoint(live[0], live[1]);
    check_live_pair_disjoint(live[0], live[2]);
    check_live_pair_disjoint(live[1], live[2]);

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

    assert_eq!(live_bytes + free_bytes, fl.pool_len);
}

#[kani::proof]
fn verify_page_aligned_interior_and_align_slot_len() {
    let offset: usize = kani::any();
    let len: usize = kani::any();
    let page_size = any_page_size();

    let actual = page_aligned_interior(offset, len, page_size);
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
    kani::assume(live[0].is_none());

    let size = match kani::any::<u8>() & 3 {
        0 => SLOT_ALIGN,
        1 => 4096 + SLOT_ALIGN,
        2 => MIN_RECLAIM_HOLE_BYTES + SLOT_ALIGN,
        _ => MIN_RECLAIM_HOLE_BYTES * 2,
    };
    let off = if let Some((idx, planned_off, overlap)) = fl.plan_alloc_from_existing(size) {
        if let Some((ov_start, ov_end)) = overlap {
            assert!(ov_start < ov_end);
            assert!(ov_start >= planned_off && ov_end <= planned_off + size);
            assert!(ov_end <= fl.pool_len);
        }
        let committed = fl.commit_alloc_from_existing(idx, size);
        assert_eq!(committed, planned_off);
        committed
    } else {
        let (off, target, pop_tail) = fl.plan_growth(fl.pool_len, size).unwrap();
        assert!(target >= fl.pool_len && target <= MAX_POOL_LEN);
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
    // Prove hole-punch safety across all supported OS/filesystem block sizes
    // (`4 KiB`, `16 KiB` Apple Silicon/APFS, and `64 KiB` ARM64/PPC64): any
    // planned chunk stays strictly aligned to `page_size`, strictly interior to
    // its free-list entry, representable in `off_t`/`i32`, and disjoint from
    // every OS page touched by any live slot.
    let page_size = any_page_size();
    let now = Instant::now();
    let (mut fl, live) = build_symbolic_two_entry_freelist(page_size, now);

    if let Some((cs, ce)) = fl.plan_reclaim_chunk(now, Duration::ZERO, RECLAIM_CHUNK_BYTES) {
        assert!(cs < ce && (cs & (page_size - 1)) == 0 && (ce & (page_size - 1)) == 0);
        assert!(ce <= fl.pool_len && ce <= MAX_POOL_LEN);
        assert!(i64::try_from(cs).is_ok() && i64::try_from(ce - cs).is_ok());
        // Must lie strictly inside one of the two free entries.
        let in_e0 = cs >= fl.entries[0].offset && ce <= fl.entries[0].offset + fl.entries[0].len;
        let in_e1 = cs >= fl.entries[1].offset && ce <= fl.entries[1].offset + fl.entries[1].len;
        assert!(in_e0 || in_e1);
        check_chunk_page_disjoint_from_slot(cs, ce, page_size, live[0]);
        check_chunk_page_disjoint_from_slot(cs, ce, page_size, live[1]);
        check_chunk_page_disjoint_from_slot(cs, ce, page_size, live[2]);
        fl.record_reclaimed(cs, ce);
        assert_freelist_invariants(&fl, &live);
    }
    std::mem::forget(fl);
}

#[kani::proof]
fn verify_raw_pool_resize_non_truncation_and_growth_bounds() {
    // Full-`usize` proof of `FreeList::plan_growth` and `MemfdRawPool::resize`
    // non-truncation/bounds contract (`S13`):
    // - `plan_growth` never shrinks (`target >= pool_len`), never exceeds
    //   `MAX_POOL_LEN` (Wayland `i32::MAX`), and guarantees `off + size <= target`.
    let pool_len: usize = kani::any();
    kani::assume(pool_len > 0 && pool_len <= MAX_POOL_LEN);
    let size: usize = kani::any();
    kani::assume(size > 0 && (size & (SLOT_ALIGN - 1)) == 0);

    let has_tail: bool = kani::any();
    let tail_len: usize = kani::any();
    let mut entries = Vec::with_capacity(1);
    if has_tail {
        kani::assume(tail_len > 0 && tail_len <= pool_len);
        let tail_off = pool_len - tail_len;
        entries.push(FreelistEntry {
            offset: tail_off,
            len: tail_len,
            last_freed_at: None,
            reclaimed: None,
        });
    }
    let fl = FreeList {
        entries,
        pool_len,
        page_size: 4096,
        punch_hole_supported: true,
        live_slots: usize::from(!has_tail || tail_len < pool_len),
        last_all_freed_at: None,
        reclaim_wake_armed: false,
        reclaim_notifier: None,
    };

    let expected_off = if has_tail {
        pool_len - tail_len
    } else {
        pool_len
    };
    let expected_needed = expected_off.checked_add(size);
    match fl.plan_growth(pool_len, size) {
        Some((off, target, pop_tail)) => {
            assert_eq!(off, expected_off);
            assert_eq!(pop_tail, has_tail);
            let needed = expected_needed.unwrap();
            assert!(needed <= MAX_POOL_LEN);
            assert!(target >= pool_len);
            assert!(target >= needed);
            assert!(target <= MAX_POOL_LEN);
            assert!(i32::try_from(target).is_ok());
            // Delta passed to `preallocate_fd_range(fd, old_len, target - old_len)`
            // never underflows or overflows.
            let delta = target - pool_len;
            assert_eq!(pool_len + delta, target);
        },
        None => {
            assert!(expected_needed.is_none_or(|n| n > MAX_POOL_LEN));
        },
    }
    std::mem::forget(fl);
}

#[kani::proof]
fn verify_disjoint_subranges_bounds_and_non_overlap() {
    // 1. Full-`usize` proof of `check_disjoint_ranges` used by `MemfdRawPool`.
    let pool_len: usize = kani::any();
    let s_off: usize = kani::any();
    let s_len: usize = kani::any();
    let d_off: usize = kani::any();
    let d_len: usize = kani::any();
    let expected_check = match (s_off.checked_add(s_len), d_off.checked_add(d_len)) {
        (Some(se), Some(de)) => {
            (se <= pool_len && de <= pool_len && (se <= d_off || de <= s_off)).then_some((se, de))
        },
        _ => None,
    };
    assert_eq!(
        check_disjoint_ranges(pool_len, s_off, s_len, d_off, d_len),
        expected_check
    );

    // 2. Concrete-buffer `disjoint_subranges` slice projection proof.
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

// Copyright 2024 Google LLC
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

fn b(y0: u32, y1: u32) -> RowBand {
    RowBand { y0, y1 }
}

fn tr(x: u32, y: u32, w: u32, h: u32) -> TileRect {
    TileRect { x, y, w, h }
}

#[test]
fn test_rect_containment_and_history_tracking() {
    let parent = tr(0, 0, 256, 256);
    let q0 = tr(0, 0, 128, 128);
    let q1 = tr(128, 0, 128, 128);
    let shifted = tr(256, 0, 128, 128);

    assert!(rect_contains(parent, parent));
    assert!(rect_contains(parent, q0));
    assert!(rect_contains(parent, q1));
    assert!(!rect_contains(q0, parent));
    assert!(!rect_contains(parent, shifted));
    assert!(!rect_contains(tr(0, 0, 128, 128), tr(1, 0, 128, 128)));
    assert!(!rect_contains(tr(10, 10, 10, 10), tr(9, 10, 10, 10)));
    assert!(rect_covered_by(q0, &[shifted, parent]));
    assert!(!rect_covered_by(shifted, &[parent]));

    // Deduplicates repeated cursor-blink rects without growing history.
    let mut hist = snapshot_rect_history(Some(&[q0]));
    for _ in 0..(MAX_TRACKED_DIRTY_RECTS * 2) {
        hist = combine_rect_history(hist, Some(&[q0]));
    }
    assert_eq!(hist, Some(vec![q0]));

    // Larger incoming parent supersedes covered quadrants in place.
    hist = combine_rect_history(hist, Some(&[q1]));
    assert_eq!(hist, Some(vec![q0, q1]));
    hist = combine_rect_history(hist, Some(&[parent]));
    assert_eq!(hist, Some(vec![parent]));
    // Subsequent quadrant inside parent is ignored.
    hist = combine_rect_history(hist, Some(&[q0]));
    assert_eq!(hist, Some(vec![parent]));

    // Exceeding `MAX_TRACKED_DIRTY_RECTS` promotes to `None` (full-slot stale).
    let distinct: Vec<TileRect> = (0..=MAX_TRACKED_DIRTY_RECTS as u32)
        .map(|i| tr(i * 128, 0, 128, 128))
        .collect();
    assert_eq!(
        snapshot_rect_history(Some(&distinct[..MAX_TRACKED_DIRTY_RECTS])),
        Some(distinct[..MAX_TRACKED_DIRTY_RECTS].to_vec())
    );
    assert_eq!(snapshot_rect_history(Some(&distinct)), None);
    assert_eq!(
        combine_rect_history(
            Some(distinct[..MAX_TRACKED_DIRTY_RECTS].to_vec()),
            Some(&distinct[MAX_TRACKED_DIRTY_RECTS..])
        ),
        None
    );

    // Non-incremental (`None`) always yields `None`.
    assert_eq!(snapshot_rect_history(None), None);
    assert_eq!(combine_rect_history(Some(vec![q0]), None), None);
    assert_eq!(combine_rect_history(None, Some(&[q0])), None);
}

#[test]
fn test_advance_two_slot_swapchain_alloc_error_preserves_state() {
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<RowBand>>)> = None;
    let mut seen_held = Vec::new();

    // First allocation failure when `back` is `None`: `back_buffer_held == false`.
    let err = advance_two_slot_swapchain(
        &mut (),
        &mut active,
        &mut back,
        Some([b(1, 2)].as_slice()),
        |_, _| false,
        |prev, cur| combine_band_history(prev, cur, 20),
        |cur| cur.map(ToOwned::to_owned),
        |_, held| {
            seen_held.push(held);
            Err(anyhow::anyhow!("oom"))
        },
    );
    assert!(err.is_err());
    assert_eq!(active, 0);
    assert_eq!(back, None);
    assert_eq!(seen_held, vec![false]);

    // Allocation failure when both `active` and `back` are held:
    // `back_buffer_held == true` and existing `back` is preserved intact.
    back = Some((1, Some(vec![b(3, 5)])));
    let err = advance_two_slot_swapchain(
        &mut (),
        &mut active,
        &mut back,
        Some([b(6, 8)].as_slice()),
        |_, _| false,
        |prev, cur| combine_band_history(prev, cur, 20),
        |cur| cur.map(ToOwned::to_owned),
        |_, held| {
            seen_held.push(held);
            Err(anyhow::anyhow!("oom"))
        },
    );
    assert!(err.is_err());
    assert_eq!(active, 0);
    assert_eq!(back, Some((1, Some(vec![b(3, 5)]))));
    assert_eq!(seen_held, vec![false, true]);
}

#[test]
fn test_frame_damage_sticky_full_and_limit_promotion() {
    let rect = Rectangle::new(1, 2, 3, 4);
    let limit = constants::SENT_DAMAGE_LIMIT;

    // `Empty` + `LIMIT` promotes directly to `Full`.
    let mut from_empty = FrameDamage::Empty;
    from_empty.add_rects(vec![rect; limit]);
    assert_eq!(from_empty, FrameDamage::Full);

    // `Empty` + `LIMIT - 1` stays `Rects`.
    let mut below_limit = FrameDamage::Empty;
    below_limit.add_rects(vec![rect; limit - 1]);
    assert_eq!(below_limit, FrameDamage::Rects(vec![rect; limit - 1]));

    // `Rects` + 1 reaching `LIMIT` promotes to `Full`, and `Full` stays sticky.
    below_limit.add_rects(vec![rect]);
    assert_eq!(below_limit, FrameDamage::Full);
    below_limit.add_rects(vec![rect]);
    assert_eq!(below_limit, FrameDamage::Full);

    // `merge_commit`: `(Empty, None | Some([]), false) -> Empty`,
    // `(Empty, None | Some([]), true) -> Full`,
    // `(Empty, Some(rects), true) -> Rects`,
    // `(Rects, None | Some([]), false) -> unchanged`,
    // `(Rects, Some(rects), false)` appends via `add_rects`, and
    // `(Rects, None | Some([]), true) -> Full`.
    let mut commit_dmg = FrameDamage::Empty;
    commit_dmg.merge_commit(None, false);
    assert_eq!(commit_dmg, FrameDamage::Empty);
    commit_dmg.merge_commit(Some(Vec::new()), false);
    assert_eq!(commit_dmg, FrameDamage::Empty);
    commit_dmg.merge_commit(None, true);
    assert_eq!(commit_dmg, FrameDamage::Full);

    let mut empty_new_buf = FrameDamage::Empty;
    empty_new_buf.merge_commit(Some(Vec::new()), true);
    assert_eq!(empty_new_buf, FrameDamage::Full);

    let mut new_buf = FrameDamage::Empty;
    new_buf.merge_commit(Some(vec![rect]), true);
    assert_eq!(new_buf, FrameDamage::Rects(vec![rect]));

    let mut partial = FrameDamage::Rects(vec![rect]);
    partial.merge_commit(None, false);
    assert_eq!(partial, FrameDamage::Rects(vec![rect]));
    partial.merge_commit(Some(Vec::new()), false);
    assert_eq!(partial, FrameDamage::Rects(vec![rect]));
    partial.merge_commit(Some(vec![rect]), false);
    assert_eq!(partial, FrameDamage::Rects(vec![rect, rect]));
    partial.merge_commit(None, true);
    assert_eq!(partial, FrameDamage::Full);

    let mut partial_empty_new_buf = FrameDamage::Rects(vec![rect]);
    partial_empty_new_buf.merge_commit(Some(Vec::new()), true);
    assert_eq!(partial_empty_new_buf, FrameDamage::Full);

    // `ensure_covered` adds uncovered rects, skips covered ones, and respects `Full`/limit.
    let mut dmg = FrameDamage::Empty;
    let big = Rectangle::new(0, 0, 100, 100);
    let inside = Rectangle::new(10, 10, 20, 20);
    let outside = Rectangle::new(100, 0, 20, 20);
    dmg.ensure_covered(big);
    assert_eq!(dmg, FrameDamage::Rects(vec![big]));
    dmg.ensure_covered(inside);
    assert_eq!(dmg, FrameDamage::Rects(vec![big]));
    dmg.ensure_covered(outside);
    assert_eq!(dmg, FrameDamage::Rects(vec![big, outside]));
    let mut near_limit = FrameDamage::Rects(vec![rect; limit - 1]);
    near_limit.ensure_covered(outside);
    assert_eq!(near_limit, FrameDamage::Full);
    near_limit.ensure_covered(big);
    assert_eq!(near_limit, FrameDamage::Full);
}

#[test]
fn test_rects_complement_exact_partition() {
    let w = 640u32;
    let h = 480u32;
    let cases: &[&[TileRect]] = &[
        &[],
        &[tr(0, 0, 640, 444)],
        &[tr(0, 36, 640, 444)],
        &[tr(200, 60, 400, 360)],
        &[tr(0, 0, 640, 480)],
        &[tr(100, 0, 200, 480)],
        &[tr(20, 40, 260, 400), tr(340, 40, 260, 400)],
        &[
            tr(10, 10, 180, 180),
            tr(240, 20, 160, 170),
            tr(30, 240, 250, 200),
            tr(360, 260, 260, 200),
        ],
    ];
    for &holes in cases {
        let parts = rects_complement(w, h, holes);
        let mut area: u64 = holes.iter().map(|r| u64::from(r.w) * u64::from(r.h)).sum();
        for (i, &p) in parts.iter().enumerate() {
            assert!(p.w > 0 && p.h > 0);
            assert!(p.x + p.w <= w && p.y + p.h <= h);
            for &hole in holes {
                assert!(!p.overlaps(hole));
            }
            for &q in &parts[..i] {
                assert!(!p.overlaps(q));
            }
            area += u64::from(p.w) * u64::from(p.h);
        }
        assert_eq!(area, u64::from(w) * u64::from(h));
    }
}

#[test]
fn test_subtract_and_complement_bounded_caps_and_exactness() {
    // Multi-rect initial subtraction (e.g. coarser `prev` partially overwritten
    // by finer `cur` quadrants) preserves exact remainder pixels.
    let initial = [tr(0, 0, 256, 256), tr(512, 0, 128, 128)];
    let holes = [
        tr(0, 0, 128, 128),
        tr(128, 0, 128, 128),
        tr(0, 128, 128, 128),
        tr(512, 0, 128, 128),
    ];
    let rem = subtract_rects_bounded(&initial, &holes, MAX_COMPLEMENT_RECTS).unwrap();
    assert_eq!(rem, vec![tr(128, 128, 128, 128)]);

    // Zero-sized frame and empty initial/holes edge cases.
    assert_eq!(
        rects_complement_bounded(0, 480, &holes, 4),
        Some(Vec::new())
    );
    assert_eq!(
        rects_complement_bounded(640, 0, &holes, 4),
        Some(Vec::new())
    );
    assert_eq!(
        subtract_rects_bounded(&[tr(0, 0, 0, 10)], &[], 0),
        Some(Vec::new())
    );

    // Exact cap enforcement even when non-intersecting tail rects push
    // `next.len()` past `max_rects` (checkerboard fragmentation).
    let mut checker = Vec::new();
    for ty in 0..8u32 {
        for tx in 0..8u32 {
            if (tx + ty) % 2 == 0 {
                checker.push(tr(tx * 64, ty * 64, 64, 64));
            }
        }
    }
    let exact = rects_complement(512, 512, &checker);
    assert_eq!(exact.len(), 32);
    assert_eq!(
        rects_complement_bounded(512, 512, &checker, 32),
        Some(exact)
    );
    assert_eq!(rects_complement_bounded(512, 512, &checker, 31), None);
    assert_eq!(rects_complement_bounded(512, 512, &checker, 16), None);

    // Initial slice already larger than `max_rects` returns `None` immediately.
    assert_eq!(subtract_rects_bounded(&checker, &[], 31), None);
    assert_eq!(subtract_rects_bounded(&checker, &[], 32), Some(checker));

    // Adversarial scattered diagonal staircase aborts cleanly under cap.
    let diag: Vec<TileRect> = (0..64u32)
        .map(|i| tr(i * 40 + 4, i * 24 + 4, 16, 12))
        .collect();
    assert_eq!(
        rects_complement_bounded(3840, 2160, &diag, MAX_COMPLEMENT_RECTS),
        None
    );

    assert!(tile_rects_in_bounds_and_disjoint(
        &[tr(0, 0, 128, 128), tr(128, 0, 128, 128)],
        256,
        256,
    ));
    assert!(tile_rects_in_bounds_and_disjoint(
        &[tr(0, 0, 0, 0), tr(0, 0, 256, 256)],
        256,
        256,
    ));
    assert!(!tile_rects_in_bounds_and_disjoint(
        &[tr(0, 0, 129, 128), tr(128, 0, 128, 128)],
        256,
        256,
    ));
    assert!(!tile_rects_in_bounds_and_disjoint(
        &[tr(128, 0, 129, 128)],
        256,
        256,
    ));
}

fn cr(src_x: u32, src_y: u32, dst_x: u32, dst_y: u32, w: u32, h: u32) -> CopyRect {
    CopyRect {
        src_x,
        src_y,
        dst_x,
        dst_y,
        w,
        h,
    }
}

#[test]
fn test_decoded_damage_from_incremental_dedup_empty_and_limit() {
    let limit = constants::SENT_DAMAGE_LIMIT;

    // Empty incremental frame -> `Empty` (does not promote to `Full`).
    assert_eq!(
        DecodedDamage::from_incremental(&[], &[]),
        DecodedDamage::empty()
    );
    assert_eq!(
        DecodedDamage::from_incremental(&[], &[tr(0, 0, 0, 10)]),
        DecodedDamage::empty()
    );

    // Tight 1-tile incremental edit -> exact single rect, 0 copy rects.
    let single = DecodedDamage::from_incremental(&[], &[tr(140, 180, 24, 32)]);
    assert_eq!(
        single,
        DecodedDamage {
            damage: FrameDamage::Rects(vec![Rectangle::new(140, 180, 24, 32)]),
            copy_rect_count: 0,
        }
    );

    // Scroll (`CopyRect`) + contained interior tile + revealed edge tile:
    // contained tile is excluded while revealed edge tile is kept.
    let scroll = cr(0, 32, 0, 0, 512, 480);
    let inside_scroll = tr(40, 40, 16, 16);
    let partial_overlap = tr(0, 472, 128, 40);
    let revealed = tr(0, 480, 512, 32);
    let scroll_dmg =
        DecodedDamage::from_incremental(&[scroll], &[inside_scroll, partial_overlap, revealed]);
    assert_eq!(
        scroll_dmg,
        DecodedDamage {
            damage: FrameDamage::Rects(vec![
                Rectangle::new(0, 0, 512, 480),
                Rectangle::new(0, 472, 128, 40),
                Rectangle::new(0, 480, 512, 32),
            ]),
            copy_rect_count: 1,
        }
    );

    // Boundary around `SENT_DAMAGE_LIMIT` without copy rects:
    // `LIMIT - 1` stays `Rects`; `LIMIT` promotes to `Full`.
    let many_tiles: Vec<TileRect> = (0..limit as u32).map(|i| tr(i * 4, 0, 2, 2)).collect();
    let below = DecodedDamage::from_incremental(&[], &many_tiles[..limit - 1]);
    assert_eq!(below.copy_rect_count, 0);
    assert!(matches!(&below.damage, FrameDamage::Rects(r) if r.len() == limit - 1));
    assert_eq!(
        DecodedDamage::from_incremental(&[], &many_tiles),
        DecodedDamage::full()
    );

    // Boundary with a `CopyRect`: tiles contained inside `copy_dst` are skipped
    // before checking `SENT_DAMAGE_LIMIT`, so `1 + (LIMIT - 2)` uncovered tiles
    // plus many contained tiles still fit in `Rects`, while one more uncovered
    // tile promotes cleanly to `Full`.
    let copy_zone = cr(0, 100, 0, 1000, 1024, 1024);
    let mut mixed_tiles: Vec<TileRect> = (0..100u32)
        .map(|i| tr((i % 10) * 16, 1000 + (i / 10) * 16, 8, 8))
        .collect();
    for i in 0..(limit - 2) as u32 {
        mixed_tiles.push(tr(i * 4, 0, 2, 2));
    }
    let just_under = DecodedDamage::from_incremental(&[copy_zone], &mixed_tiles);
    assert_eq!(just_under.copy_rect_count, 1);
    assert!(matches!(&just_under.damage, FrameDamage::Rects(r) if r.len() == limit - 1));

    mixed_tiles.push(tr(4000, 0, 2, 2));
    assert_eq!(
        DecodedDamage::from_incremental(&[copy_zone], &mixed_tiles),
        DecodedDamage::full()
    );
}

#[test]
fn test_frame_damage_merge_decoded_commit_selection_scroll_and_coalescing() {
    let limit = constants::SENT_DAMAGE_LIMIT;

    // 1. Full decoded damage (new buffer / resize / non-incremental) always
    //    produces `FrameDamage::Full`, even when app reported tiny damage.
    let mut full = FrameDamage::Empty;
    full.merge_decoded_commit(
        DecodedDamage::full(),
        Some(vec![Rectangle::new(0, 0, 4, 4)]),
    );
    assert_eq!(full, FrameDamage::Full);

    // 2. Empty decoded damage never promotes `Empty` or `Rects` to `Full`,
    //    even if app damage is `None` or full-screen.
    let mut empty = FrameDamage::Empty;
    empty.merge_decoded_commit(DecodedDamage::empty(), None);
    assert_eq!(empty, FrameDamage::Empty);
    empty.merge_decoded_commit(
        DecodedDamage::empty(),
        Some(vec![Rectangle::new(0, 0, 3840, 2160)]),
    );
    assert_eq!(empty, FrameDamage::Empty);

    let keep = Rectangle::new(10, 20, 30, 40);
    let mut partial = FrameDamage::Rects(vec![keep]);
    partial.merge_decoded_commit(DecodedDamage::empty(), None);
    assert_eq!(partial, FrameDamage::Rects(vec![keep]));

    // 3. Remote app reporting full-surface (`None`, `Some([])`, non-positive,
    //    `(0, 0, 3840, 2160)`, or saturating `(0, 0, i32::MAX, i32::MAX)`) on a
    //    tiny 1-tile edit emits ONLY the tight cropped tile rect.
    let tight = tr(140, 180, 24, 32);
    let tight_rect = Rectangle::new(140, 180, 24, 32);
    let dec_tight = DecodedDamage::from_incremental(&[], &[tight]);
    for app_damage in [
        None,
        Some(Vec::new()),
        Some(vec![
            Rectangle::new(0, 0, 0, 0),
            Rectangle::new(5, 5, -4, 10),
        ]),
        Some(vec![Rectangle::new(0, 0, 3840, 2160)]),
        Some(vec![Rectangle::new(0, 0, i32::MAX, i32::MAX); 8]),
        // Equal area prefers `dec_rects`.
        Some(vec![Rectangle::new(0, 0, 24, 32)]),
    ] {
        let mut dmg = FrameDamage::Empty;
        dmg.merge_decoded_commit(dec_tight.clone(), app_damage);
        assert_eq!(dmg, FrameDamage::Rects(vec![tight_rect]));
    }

    // 4. Remote app reporting strictly smaller non-empty damage than an
    //    uncropped `128x128` tile keeps the tighter app damage.
    let uncropped = DecodedDamage::from_incremental(&[], &[tr(0, 0, 128, 128)]);
    let strip1 = Rectangle::new(0, 0, 128, 2);
    let strip2 = Rectangle::new(0, 126, 128, 2);
    let mut tighter = FrameDamage::Empty;
    tighter.merge_decoded_commit(uncropped.clone(), Some(vec![strip1, strip2]));
    assert_eq!(tighter, FrameDamage::Rects(vec![strip1, strip2]));

    // App sending `>= SENT_DAMAGE_LIMIT` tiny rects (smaller total area) must
    // NOT blow up to `Full` when `dec_rects` fits under the limit.
    let tiny_many = vec![Rectangle::new(0, 0, 1, 1); limit];
    let mut bounded = FrameDamage::Empty;
    bounded.merge_decoded_commit(uncropped, Some(tiny_many));
    assert_eq!(
        bounded,
        FrameDamage::Rects(vec![Rectangle::new(0, 0, 128, 128)])
    );

    // 5. Scroll safety: when app damage is strictly smaller than decoded scroll
    //    damage, keep tighter app damage while still ensuring every `copy_dst`
    //    is covered (without duplicating an already-covered `copy_dst`).
    let scroll = cr(0, 16, 0, 0, 640, 496);
    let scroll_dst = scroll.dst_damage_rect();
    let revealed_tile = tr(0, 384, 128, 128);
    let dec_scroll = DecodedDamage::from_incremental(&[scroll], &[revealed_tile]);

    let tight_strip = Rectangle::new(0, 496, 128, 16);
    let mut omitted_copy = FrameDamage::Empty;
    omitted_copy.merge_decoded_commit(dec_scroll.clone(), Some(vec![tight_strip]));
    assert_eq!(
        omitted_copy,
        FrameDamage::Rects(vec![tight_strip, scroll_dst])
    );

    let mut included_copy = FrameDamage::Empty;
    included_copy.merge_decoded_commit(dec_scroll, Some(vec![scroll_dst, tight_strip]));
    assert_eq!(
        included_copy,
        FrameDamage::Rects(vec![scroll_dst, tight_strip])
    );

    // 6. Multi-frame coalescing while waiting on host frame callback unions
    //    rects cleanly and promotes to `Full` at `SENT_DAMAGE_LIMIT`.
    let mut coalesced = FrameDamage::Empty;
    for i in 0..(limit - 1) as i32 {
        let dec = DecodedDamage::from_incremental(&[], &[tr(i as u32 * 4, 0, 2, 2)]);
        coalesced.merge_decoded_commit(dec, Some(vec![Rectangle::new(0, 0, 3840, 2160)]));
    }
    assert!(matches!(&coalesced, FrameDamage::Rects(r) if r.len() == limit - 1));
    coalesced.merge_decoded_commit(
        DecodedDamage::from_incremental(&[], &[tr(2000, 0, 2, 2)]),
        None,
    );
    assert_eq!(coalesced, FrameDamage::Full);

    // `Full` stays sticky across subsequent tight incremental commits.
    coalesced.merge_decoded_commit(dec_tight, Some(vec![tight_rect]));
    assert_eq!(coalesced, FrameDamage::Full);
}

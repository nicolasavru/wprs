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

//! Kani bounded model-checking proofs for `MotionBypassTracker` streak
//! saturation, threshold activation, reset, overflow-free dirty/hit math, and
//! active-band `SlotDirty` / `QuadBbox` / `merge_cropped_quad_slots` invariants.

use super::MOTION_BYPASS_DIRTY_PCT;
use super::MOTION_BYPASS_HIT_PCT;
use super::MOTION_BYPASS_STREAK_THRESHOLD;
use super::MotionBypassTracker;
use super::QuadBbox;
use super::SlotDirty;
use super::merge_cropped_quad_slots;
use super::quad_grid_slot;
use crate::filtering::tile_hash::RectScanMeta;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::TILE_PIXELS;
use crate::format::TileRect;
use crate::format::tile_quadrants;

#[kani::proof]
#[kani::unwind(12)]
fn verify_motion_bypass_tracker_streak_and_reset() {
    let mut tracker = MotionBypassTracker::default();
    assert!(!tracker.is_bypassing());

    let mut consecutive = 0u8;
    let steps: usize = kani::any();
    kani::assume(steps <= 10);

    for _ in 0..steps {
        let is_churn: bool = kani::any();
        if is_churn {
            tracker.record_churn();
            consecutive = consecutive.saturating_add(1);
        } else {
            tracker.reset();
            consecutive = 0;
        }
        assert_eq!(
            tracker.is_bypassing(),
            consecutive >= MOTION_BYPASS_STREAK_THRESHOLD
        );
    }

    let mut saturated = MotionBypassTracker {
        churn_streak: kani::any(),
        bypass_active: false,
    };
    let before = saturated.churn_streak;
    saturated.record_churn();
    assert_eq!(saturated.churn_streak, before.saturating_add(1));
    assert_eq!(
        saturated.is_bypassing(),
        saturated.churn_streak >= MOTION_BYPASS_STREAK_THRESHOLD
    );

    saturated.reset();
    assert_eq!(saturated.churn_streak, 0);
    assert!(!saturated.is_bypassing());
}

#[kani::proof]
fn verify_motion_bypass_ratio_thresholds_no_overflow() {
    let surface_px: u64 = kani::any();
    let non_solid_px: u64 = kani::any();
    let hit_px: u64 = kani::any();
    kani::assume(hit_px <= non_solid_px);

    let dirty_threshold = surface_px.saturating_mul(MOTION_BYPASS_DIRTY_PCT);
    let is_churn = non_solid_px > 0
        && non_solid_px.saturating_mul(100) >= dirty_threshold
        && hit_px.saturating_mul(100) < non_solid_px.saturating_mul(MOTION_BYPASS_HIT_PCT);

    if non_solid_px == 0 || hit_px == non_solid_px {
        assert!(!is_churn);
    }
    if surface_px == 0 && non_solid_px > 0 && hit_px == 0 {
        assert!(is_churn);
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_active_band_slot_dirty_quad_bbox_and_merge_invariants() {
    // 1. `SlotDirty::encode_cropped` / `decode` lossless roundtrip over the
    // full `128x128` quadrant domain and non-collision with `CLEAN_RAW`/`FULL_RAW`.
    let min_x: u8 = kani::any();
    let max_x: u8 = kani::any();
    let min_y: u8 = kani::any();
    let max_y: u8 = kani::any();
    let has_quad_hash: bool = kani::any();
    kani::assume(min_x < max_x && usize::from(max_x) <= SUBTILE_W);
    kani::assume(min_y < max_y && usize::from(max_y) <= SUBTILE_H);

    let raw = SlotDirty::encode_cropped(min_x, max_x, min_y, max_y, has_quad_hash);
    assert_ne!(raw, SlotDirty::CLEAN_RAW);
    assert_ne!(raw, SlotDirty::FULL_RAW);
    assert_eq!(
        SlotDirty::decode(raw),
        SlotDirty::Cropped {
            min_x,
            max_x,
            min_y,
            max_y,
            has_quad_hash,
        }
    );
    assert_eq!(SlotDirty::decode(SlotDirty::CLEAN_RAW), SlotDirty::Clean);
    assert_eq!(SlotDirty::decode(SlotDirty::FULL_RAW), SlotDirty::Full);

    // 2. `QuadBbox::record_row` maintains tight bounds, monotonic escalation to
    // `full`, and `full_count` parity across a 2-quadrant active band (`SB35`).
    let max_crop_area: usize = kani::any();
    kani::assume(max_crop_area <= SUBTILE_W * SUBTILE_H);
    let mut bboxes = [QuadBbox::CLEAN; 2];
    let mut full_count = 0usize;
    for bbox in &mut bboxes {
        if kani::any() {
            let ry: usize = kani::any();
            let fx: usize = kani::any();
            let lx: usize = kani::any();
            kani::assume(ry < SUBTILE_H && fx < lx && lx <= SUBTILE_W);
            let escalated = bbox.record_row(ry, fx, lx, max_crop_area);
            if escalated {
                full_count += 1;
            }
            assert!(bbox.is_dirty());
            assert_eq!(bbox.full, escalated);
            assert!(bbox.min_x < bbox.max_x && usize::from(bbox.max_x) <= SUBTILE_W);
            assert!(bbox.min_y < bbox.max_y && usize::from(bbox.max_y) <= SUBTILE_H);
        }
    }
    assert_eq!(full_count, bboxes.iter().filter(|b| b.full).count());

    // 3. `merge_cropped_quad_slots` never overlaps any `None` sibling quadrant
    // and keeps every output rect inside `parent` and `<= TILE_PIXELS`.
    let parent = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let (quads, n_quads) = tile_quadrants(parent);
    assert_eq!(n_quads, 4);
    let mut grid: [Option<(TileRect, RectScanMeta)>; 4] = [None; 4];
    let mut present = [false; 4];
    for q in 0..4 {
        let slot = quad_grid_slot(parent, quads[q]);
        assert_eq!(slot, q);
        if kani::any() {
            present[q] = true;
            let qx0: u8 = kani::any();
            let qx1: u8 = kani::any();
            let qy0: u8 = kani::any();
            let qy1: u8 = kani::any();
            kani::assume(qx0 < qx1 && usize::from(qx1) <= SUBTILE_W);
            kani::assume(qy0 < qy1 && usize::from(qy1) <= SUBTILE_H);
            let cr = SlotDirty::cropped_rect(quads[q], qx0, qx1, qy0, qy1);
            grid[q] = Some((cr, RectScanMeta::UNKNOWN));
        }
    }
    merge_cropped_quad_slots(&mut grid);
    for (i, slot) in grid.iter().enumerate() {
        if let Some((r, _)) = *slot {
            assert!(r.w > 0 && r.h > 0);
            assert!(r.x + r.w <= parent.w && r.y + r.h <= parent.h);
            assert!(u64::from(r.w) * u64::from(r.h) <= TILE_PIXELS as u64);
            // Must never overlap any absent (`!present[q]`) quadrant.
            for (q, &was_present) in present.iter().enumerate() {
                if !was_present {
                    assert!(!r.overlaps(quads[q]));
                }
            }
            // Pairwise disjoint across surviving merged slots.
            for other in grid.iter().skip(i + 1).flatten() {
                assert!(!r.overlaps(other.0));
            }
        }
    }
}

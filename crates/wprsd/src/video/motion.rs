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

//! Lightweight 16-probe coherent rigid-translation estimator for vetoing false
//! AV1 video-mode entry during smooth/inertial scrolling when exact `CopyRect`
//! hashes miss (e.g., fractional scaling, subpixel AA, or translucent overlays).

use std::time::Duration;

/// Decay window after the most recent scroll/drag/navigation-key input during
/// which coherent rigid translation vetoes AV1 entry on untagged surfaces.
pub const SCROLL_INERTIA_WINDOW: Duration = Duration::from_millis(1_500);

const PATCH_DIM: usize = 16;
const PATCH_PIXELS: usize = PATCH_DIM * PATCH_DIM;
#[cfg(not(miri))]
const GRID_SIDE: usize = 4;
#[cfg(miri)]
const GRID_SIDE: usize = 2;
const EDGE_MARGIN: usize = 16;
const MIN_PATCH_CONTRAST: u8 = 16;
const MIN_ACTIVE_PATCHES: usize = 4;
#[cfg(not(miri))]
const COARSE_1D_RANGE: i32 = 256;
#[cfg(miri)]
const COARSE_1D_RANGE: i32 = 8;
// Step by 1 px along pure vertical/horizontal scroll axes so sharp 1 px UI
// edges and odd-pixel scrolls (e.g. `dy = -37`) match directly.
const COARSE_1D_STEP: i32 = 1;
#[cfg(not(miri))]
const COARSE_2D_RANGE: i32 = 96;
#[cfg(miri)]
const COARSE_2D_RANGE: i32 = 8;
const COARSE_2D_STEP: i32 = 8;
#[cfg(not(miri))]
const FINE_RADIUS: i32 = 4;
#[cfg(miri)]
const FINE_RADIUS: i32 = 1;
const INLIER_MAX_MAE: f32 = 12.0;
const MIN_INLIER_RATIO: f32 = 0.70;
const MAX_COHERENT_MAE: f32 = 14.0;
const NEAR_EXACT_MAX_DIFF: u8 = 3;

/// Result of estimating a single global rigid translation `(dx, dy)` from the
/// previous probe snapshot into the current frame (`cur(x + dx, y + dy) ≈ prev(x, y)`).
#[derive(Debug, Copy, Clone, PartialEq, Default)]
pub struct MotionSummary {
    pub coherent_translation: bool,
    pub dx: i32,
    pub dy: i32,
    pub inlier_ratio: f32,
    pub near_exact_ratio: f32,
    pub mean_abs_err: f32,
}

#[derive(Debug, Clone)]
struct LumaPatch {
    x: i32,
    y: i32,
    luma: [u8; PATCH_PIXELS],
}

/// Compact (`<= 4 KiB`) grid of up to 16 textured `16x16` BT.601 luma patches
/// captured from a prior BGRA shadow buffer.
#[derive(Debug, Clone)]
pub struct MotionProbeSnapshot {
    width: u32,
    height: u32,
    patches: Vec<LumaPatch>,
}

#[inline]
fn bgra_to_luma(bgra: &[u8]) -> u8 {
    let b = u32::from(bgra[0]);
    let g = u32::from(bgra[1]);
    let r = u32::from(bgra[2]);
    ((77 * r + 150 * g + 29 * b) >> 8) as u8
}

impl MotionProbeSnapshot {
    /// Samples up to `4x4` textured `16x16` luma patches from `bgra`, dropping
    /// flat patches with contrast `< MIN_PATCH_CONTRAST`.
    pub fn capture(bgra: &[u8], stride: usize, width: u32, height: u32) -> Self {
        let w = width as usize;
        let h = height as usize;
        let mut patches = Vec::with_capacity(GRID_SIDE * GRID_SIDE);
        let min_span = PATCH_DIM + 2 * EDGE_MARGIN;
        if w < min_span || h < min_span || stride < w * 4 || bgra.len() < h * stride {
            return Self {
                width,
                height,
                patches,
            };
        }
        let span_x = w - min_span;
        let span_y = h - min_span;
        for gy in 0..GRID_SIDE {
            let py = EDGE_MARGIN + (span_y * (gy * 2 + 1)) / (GRID_SIDE * 2);
            for gx in 0..GRID_SIDE {
                let px = EDGE_MARGIN + (span_x * (gx * 2 + 1)) / (GRID_SIDE * 2);
                let mut luma = [0u8; PATCH_PIXELS];
                let mut lo = u8::MAX;
                let mut hi = 0u8;
                for dy in 0..PATCH_DIM {
                    let row_off = (py + dy) * stride + px * 4;
                    let dst_off = dy * PATCH_DIM;
                    for dx in 0..PATCH_DIM {
                        let yv = bgra_to_luma(&bgra[row_off + dx * 4..row_off + dx * 4 + 3]);
                        luma[dst_off + dx] = yv;
                        lo = lo.min(yv);
                        hi = hi.max(yv);
                    }
                }
                if hi - lo >= MIN_PATCH_CONTRAST {
                    patches.push(LumaPatch {
                        x: px as i32,
                        y: py as i32,
                        luma,
                    });
                }
            }
        }
        Self {
            width,
            height,
            patches,
        }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn patch_count(&self) -> usize {
        self.patches.len()
    }
}

fn score_shift_strided(
    patches: &[LumaPatch],
    cur_bgra: &[u8],
    stride: usize,
    max_x: i32,
    max_y: i32,
    dx: i32,
    dy: i32,
    step: usize,
) -> Option<u64> {
    let mut sad = 0u64;
    let mut count = 0u64;
    for p in patches {
        let nx = p.x + dx;
        let ny = p.y + dy;
        if nx < 0 || ny < 0 || nx > max_x || ny > max_y {
            continue;
        }
        let nxu = nx as usize;
        let nyu = ny as usize;
        for ry in (0..PATCH_DIM).step_by(step) {
            let cur_row = (nyu + ry) * stride + nxu * 4;
            let p_row = ry * PATCH_DIM;
            for rx in (0..PATCH_DIM).step_by(step) {
                let cv = bgra_to_luma(&cur_bgra[cur_row + rx * 4..cur_row + rx * 4 + 3]);
                sad += u64::from(p.luma[p_row + rx].abs_diff(cv));
            }
        }
        count += 1;
    }
    if (count as usize) < MIN_ACTIVE_PATCHES {
        None
    } else {
        // Scale by 16 for deterministic integer mean comparison.
        Some((sad << 4) / count)
    }
}

/// Estimates whether `cur_bgra` is a coherent non-zero rigid translation of
/// `prev`, using a coarse-to-fine search over the up-to-16 stored `16x16`
/// patches and returning per-patch inlier and near-exact (`|Δ| <= 3`) ratios.
pub fn estimate_coherent_translation(
    prev: &MotionProbeSnapshot,
    cur_bgra: &[u8],
    stride: usize,
    width: u32,
    height: u32,
    hint: Option<(i32, i32)>,
) -> MotionSummary {
    let w = width as usize;
    let h = height as usize;
    if prev.width != width
        || prev.height != height
        || prev.patches.len() < MIN_ACTIVE_PATCHES
        || stride < w * 4
        || cur_bgra.len() < h * stride
        || w <= PATCH_DIM
        || h <= PATCH_DIM
    {
        return MotionSummary::default();
    }

    let max_x = (w - PATCH_DIM) as i32;
    let max_y = (h - PATCH_DIM) as i32;
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut best_score = u64::MAX;

    let mut try_coarse = |dx: i32, dy: i32| {
        if dx == 0 && dy == 0 {
            return;
        }
        if let Some(score) =
            score_shift_strided(&prev.patches, cur_bgra, stride, max_x, max_y, dx, dy, 4)
            && score < best_score
        {
            best_score = score;
            best_dx = dx;
            best_dy = dy;
        }
    };

    if let Some((hx, hy)) = hint {
        try_coarse(hx, hy);
    }
    let range_y = COARSE_1D_RANGE.min(max_y);
    let mut dy = -range_y;
    while dy <= range_y {
        try_coarse(0, dy);
        dy += COARSE_1D_STEP;
    }
    let range_x = COARSE_1D_RANGE.min(max_x);
    let mut dx = -range_x;
    while dx <= range_x {
        try_coarse(dx, 0);
        dx += COARSE_1D_STEP;
    }
    let r2x = COARSE_2D_RANGE.min(max_x);
    let r2y = COARSE_2D_RANGE.min(max_y);
    let mut y2 = -r2y;
    while y2 <= r2y {
        if y2 != 0 {
            let mut x2 = -r2x;
            while x2 <= r2x {
                if x2 != 0 {
                    try_coarse(x2, y2);
                }
                x2 += COARSE_2D_STEP;
            }
        }
        y2 += COARSE_2D_STEP;
    }

    if best_score == u64::MAX {
        return MotionSummary::default();
    }

    // Fine refinement on an 8x8 strided grid around the coarse winner.
    let mut fine_dx = best_dx;
    let mut fine_dy = best_dy;
    let mut fine_score = u64::MAX;
    for oy in -FINE_RADIUS..=FINE_RADIUS {
        for ox in -FINE_RADIUS..=FINE_RADIUS {
            let cdx = best_dx + ox;
            let cdy = best_dy + oy;
            if cdx == 0 && cdy == 0 {
                continue;
            }
            if let Some(score) =
                score_shift_strided(&prev.patches, cur_bgra, stride, max_x, max_y, cdx, cdy, 2)
                && score < fine_score
            {
                fine_score = score;
                fine_dx = cdx;
                fine_dy = cdy;
            }
        }
    }
    if fine_score == u64::MAX {
        return MotionSummary::default();
    }

    // Full 16x16 verification for inlier_ratio, near_exact_ratio, and MAE.
    let mut total_patches = 0u32;
    let mut inliers = 0u32;
    let mut near_exact = 0u64;
    let mut total_sad = 0u64;
    for p in &prev.patches {
        let nx = p.x + fine_dx;
        let ny = p.y + fine_dy;
        if nx < 0 || ny < 0 || nx > max_x || ny > max_y {
            continue;
        }
        let nxu = nx as usize;
        let nyu = ny as usize;
        let mut p_sad = 0u64;
        for ry in 0..PATCH_DIM {
            let cur_row = (nyu + ry) * stride + nxu * 4;
            let p_row = ry * PATCH_DIM;
            for rx in 0..PATCH_DIM {
                let cv = bgra_to_luma(&cur_bgra[cur_row + rx * 4..cur_row + rx * 4 + 3]);
                let diff = p.luma[p_row + rx].abs_diff(cv);
                p_sad += u64::from(diff);
                near_exact += u64::from(diff <= NEAR_EXACT_MAX_DIFF);
            }
        }
        total_patches += 1;
        total_sad += p_sad;
        if (p_sad as f32) / (PATCH_PIXELS as f32) <= INLIER_MAX_MAE {
            inliers += 1;
        }
    }

    if (total_patches as usize) < MIN_ACTIVE_PATCHES {
        return MotionSummary::default();
    }
    let total_px = f32::from((total_patches as u16).saturating_mul(PATCH_PIXELS as u16));
    let inlier_ratio = (inliers as f32) / (total_patches as f32);
    let near_exact_ratio = (near_exact as f32) / total_px;
    let mean_abs_err = (total_sad as f32) / total_px;
    let coherent_translation = (fine_dx != 0 || fine_dy != 0)
        && inlier_ratio >= MIN_INLIER_RATIO
        && mean_abs_err <= MAX_COHERENT_MAE;

    MotionSummary {
        coherent_translation,
        dx: fine_dx,
        dy: fine_dy,
        inlier_ratio,
        near_exact_ratio,
        mean_abs_err,
    }
}

#[cfg(test)]
#[path = "motion_tests.rs"]
mod tests;

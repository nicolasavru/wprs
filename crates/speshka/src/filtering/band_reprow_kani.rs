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

//! Kani bounded model-checking proofs for `BandRepRow` color transforms,
//! `SOBOL_64` sampling bounds, and `Sel_S8` row-pair/equality scalar bounds.

use super::SOBOL_64;
use super::row_first_diff_x_rgb_scalar;
use super::rows_eq_rgb_scalar;
use super::scan_sel_s8_row_pair_scalar;
use super::subgreen_fwd_rgb;
use super::subgreen_inv_rgb;
use crate::format::TILE_H;
use crate::format::TILE_W;
use crate::vec4u8::Vec4u8;

#[kani::proof]
fn verify_band_reprow_subgreen_and_sobol_bounds() {
    // 1. Full 24-bit RGB bijection for `subgreen_fwd_rgb` / `subgreen_inv_rgb`.
    let b: u8 = kani::any();
    let g: u8 = kani::any();
    let r: u8 = kani::any();
    let sg = subgreen_fwd_rgb(b, g, r);
    assert_eq!(subgreen_inv_rgb(sg), Vec4u8(b, g, r, 0xFF));

    // 2. Every `SOBOL_64` LUT point maps strictly inside `[0, tw) x [0, th)`
    // across every valid `1..=TILE_W` x `1..=TILE_H` tile without overflow.
    let tw: usize = kani::any();
    let th: usize = kani::any();
    let idx: usize = kani::any();
    kani::assume((1..=TILE_W).contains(&tw) && (1..=TILE_H).contains(&th));
    kani::assume(idx < SOBOL_64.len());
    let (sx, sy) = SOBOL_64[idx];
    let px = (usize::from(sx) * tw) >> 8;
    let py = (usize::from(sy) * th) >> 8;
    assert!(px < tw);
    assert!(py < th);
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_band_reprow_sel_s8_and_row_diff_bounds() {
    let tw: usize = kani::any();
    kani::assume((2..=4).contains(&tw));
    let mut r0 = [Vec4u8(0, 0, 0, 0); 4];
    let mut r1 = [Vec4u8(0, 0, 0, 0); 4];
    for i in 0..tw {
        r0[i] = Vec4u8(kani::any(), kani::any(), kani::any(), kani::any());
        r1[i] = Vec4u8(kani::any(), kani::any(), kani::any(), kani::any());
    }

    // SAFETY: `r0` and `r1` each contain `tw` (`2..=4`) initialized pixels.
    let counts = unsafe { scan_sel_s8_row_pair_scalar(r0.as_ptr(), r1.as_ptr(), tw) };
    assert!(counts.h_nf <= tw - 1);
    assert!(counts.h_s8 <= counts.h_nf);
    assert!(counts.h_sh24 <= counts.h_nf);
    assert!(counts.v_nf <= tw);
    assert!(counts.v_s8 <= counts.v_nf);

    // SAFETY: `r0` and `r1` each contain `tw` initialized pixels.
    let eq = unsafe { rows_eq_rgb_scalar(r0.as_ptr(), r1.as_ptr(), tw) };
    // SAFETY: `r0` and `r1` each contain `tw` initialized pixels.
    let first_diff = unsafe { row_first_diff_x_rgb_scalar(r0.as_ptr(), r1.as_ptr(), tw) };
    assert_eq!(eq, usize::from(first_diff) == tw);
    assert_eq!(eq, counts.v_nf == 0);
}

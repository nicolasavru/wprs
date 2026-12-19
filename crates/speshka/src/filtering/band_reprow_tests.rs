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

use std::mem::MaybeUninit;
use std::num::NonZeroUsize;

use super::*;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::arch::ScalarKernel;
use crate::filtering::arch::Tier;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::view::DisjointImageMut;
use crate::format::BandRepRowBand;
use crate::format::BandRepRowPlan;
use crate::format::BufferFormat;
use crate::format::BufferMetadata;
use crate::format::CompressionMode;
use crate::format::MAX_BAND_REPROW_BANDS;
use crate::format::TILE_H;
use crate::format::TileRect;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;

fn make_lcg_u32(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 32) as u32
}

/// Byte-by-byte reference implementation of `BandRepRowPlan` band extraction +
/// `PAD_TOP_MAX24` for fuzzing parity against `[u64; 4]` bitmask extraction.
fn reference_bands_from_bytes(
    tw: usize,
    th: usize,
    is_rep: &[bool],
) -> (Vec<usize>, Vec<BandRepRowBand>, bool, usize, usize) {
    assert_eq!(is_rep.len(), th);
    assert!(!is_rep[0]);
    let mut tmpl_rows = Vec::new();
    let mut is_gap = vec![false; th];
    for y in 0..th {
        let is_tmpl = !is_rep[y] && y + 1 < th && is_rep[y + 1];
        if is_tmpl {
            tmpl_rows.push(y);
        }
        is_gap[y] = is_rep[y] || is_tmpl;
    }

    let mut bands = Vec::new();
    let mut y = 0usize;
    while y < th {
        if !is_gap[y] {
            let mut y1 = y;
            while y1 < th && !is_gap[y1] {
                y1 += 1;
            }
            let h = (y1 - y) as u16;
            bands.push(BandRepRowBand {
                y0: y as u16,
                h,
                pad_h: h,
            });
            y = y1;
        } else {
            y += 1;
        }
    }

    let mut target = 0u16;
    for b in &bands {
        if (3..=24).contains(&b.h) && b.h > target {
            target = b.h;
        }
    }
    if target > 0 {
        for b in &mut bands {
            if b.h >= 3 && b.h < target {
                b.pad_h = target;
            }
        }
    }

    let mut n_small = 0usize;
    let mut big_rows = 0usize;
    let mut small_pad_rows = 0usize;
    for b in &bands {
        if b.h as usize > BAND_REPROW_BIGROW_MAX_H {
            big_rows += b.h as usize;
        } else {
            n_small += 1;
            small_pad_rows += b.pad_h as usize;
        }
    }
    let needs_fallback = bands.len() == 1
        && bands[0].y0 == 0
        && bands[0].h as usize == th
        && th <= BAND_REPROW_BIGROW_MAX_H;
    let min_len = (tmpl_rows.len() + big_rows) * tw * 3 + n_small * tw.div_ceil(8);
    let max_len = min_len + small_pad_rows * tw * 3;
    (tmpl_rows, bands, needs_fallback, min_len, max_len)
}

#[test]
fn test_sobol_64_is_row_sorted_and_stratified_0_6_2_net() {
    // Strictly sorted by `(y, x)`, all coordinates in `[2, 254]`.
    for i in 0..64 {
        let (x, y) = SOBOL_64[i];
        assert!((2..=254).contains(&x), "x out of range: {x}");
        assert!((2..=254).contains(&y), "y out of range: {y}");
        if i > 0 {
            let (px, py) = SOBOL_64[i - 1];
            assert!(
                py < y || (py == y && px < x),
                "SOBOL_64 not strictly row-sorted at {i}: ({px},{py}) vs ({x},{y})"
            );
        }
    }

    // Exact `(0, 6, 2)`-net property: every dyadic `2^a x 2^b` partition with
    // `a + b == 6` contains exactly 1 point per cell.
    for a in 0..=6u32 {
        let b = 6 - a;
        let nx = 1usize << a;
        let ny = 1usize << b;
        let mut counts = vec![0u32; nx * ny];
        for &(x, y) in &SOBOL_64 {
            let cx = (usize::from(x) * nx) >> 8;
            let cy = (usize::from(y) * ny) >> 8;
            counts[cy * nx + cx] += 1;
        }
        assert!(
            counts.iter().all(|&c| c == 1),
            "SOBOL_64 failed (0,6,2)-net check for {nx}x{ny} grid"
        );
    }
}

#[test]
fn test_find_dominant_bg_sobol64_resists_period16_ui_aliasing() {
    // Period-16 horizontal stripes: 3 foreground rows every 16 rows (true bg = 81.25%).
    // A naive 16x16 grid starting on row 0 or 1 aliases 100% onto the stripe.
    let w = 256usize;
    let h = 256usize;
    let bg = Vec4u8(30, 34, 42, 0xFF);
    let fg = Vec4u8(220, 210, 200, 0xFF);
    let mut pixels = vec![bg; w * h];
    for y in 0..h {
        if (y % 16) < 3 {
            pixels[y * w..(y + 1) * w].fill(fg);
        }
    }
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, w, h, w);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: w as u32,
        h: h as u32,
    };
    assert_eq!(find_dominant_bg_sobol64(img, rect), [bg.0, bg.1, bg.2]);
}

#[test]
fn test_band_reprow_plan_bitmask_matches_reference_across_word_boundaries() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let heights = [
        1, 2, 3, 7, 8, 9, 15, 16, 48, 49, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256,
    ];
    let n_trials = if cfg!(miri) { 2 } else { 40 };

    for &th in &heights {
        for trial in 0..n_trials {
            let mut is_rep = vec![false; th];
            match trial {
                // Zero repeated rows.
                0 => {},
                // All repeated rows after row 0.
                1 => {
                    for slot in is_rep.iter_mut().skip(1) {
                        *slot = true;
                    }
                },
                // Maximum band count (alternating active + tmpl + rep).
                2 => {
                    for (y, slot) in is_rep.iter_mut().enumerate().skip(1) {
                        *slot = (y % 3) == 2;
                    }
                },
                // Random sparse/dense densities.
                _ => {
                    let threshold = ((trial * 17) % 90) as u32 + 5;
                    for slot in is_rep.iter_mut().skip(1) {
                        *slot = (make_lcg_u32(&mut seed) % 100) < threshold;
                    }
                },
            }

            let mut wire = vec![0u8; th.div_ceil(8)];
            for (y, &r) in is_rep.iter().enumerate() {
                if r {
                    wire[y >> 3] |= 1u8 << (y & 7);
                }
            }

            let tw = 127usize;
            let plan = BandRepRowPlan::from_wire_bytes(tw, th, &wire).unwrap();
            assert_eq!(plan.to_is_rep_bytes(th), wire);
            assert!(plan.bands().len() <= MAX_BAND_REPROW_BANDS);

            let (ref_tmpl, ref_bands, ref_fb, ref_min, ref_max) =
                reference_bands_from_bytes(tw, th, &is_rep);
            let mut got_tmpl = Vec::new();
            for (wi, &word) in plan.tmpl_words.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    got_tmpl.push(wi * 64 + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
            assert_eq!(got_tmpl, ref_tmpl, "tmpl mismatch th={th} trial={trial}");
            assert_eq!(
                plan.bands(),
                ref_bands.as_slice(),
                "bands mismatch th={th} trial={trial}"
            );
            assert_eq!(plan.needs_fallback_bg, ref_fb);
            assert_eq!(plan.min_stream_len, ref_min);
            assert_eq!(plan.max_stream_len, ref_max);
        }
    }
}

struct CrossTierParityCheck<'a> {
    r0: &'a [Vec4u8],
    r1: &'a [Vec4u8],
    band: &'a [Vec4u8],
    stride_px: usize,
    tw: usize,
    bh: usize,
    pad_h: usize,
    tmpl: Option<&'a [Vec4u8]>,
    solid_rgb: [u8; 3],
}

impl WithRowKernel for CrossTierParityCheck<'_> {
    type Output = (SelS8RowCounts, bool, Vec<u8>, Vec<u8>, Vec<Vec4u8>);

    fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
        // SAFETY: Test slices match `tw` and `bh * stride_px`.
        let sel =
            unsafe { kernel.scan_sel_s8_row_pair(self.r0.as_ptr(), self.r1.as_ptr(), self.tw) };
        // SAFETY: Test slices match `tw`.
        let eq = unsafe { kernel.rows_eq_rgb(self.r0.as_ptr(), self.r1.as_ptr(), self.tw) };

        let mut mask = vec![0xAAu8; self.tw.div_ceil(8)];
        let mut encoded = vec![0xCCu8; self.tw * self.pad_h * 3];
        let tmpl_ptr = self.tmpl.map(<[Vec4u8]>::as_ptr);
        // SAFETY: Buffers sized to exact contract.
        let written = unsafe {
            kernel.encode_sc_band::<false>(
                self.band.as_ptr(),
                self.stride_px,
                self.tw,
                self.bh,
                self.pad_h,
                tmpl_ptr,
                self.solid_rgb,
                &mut mask,
                &mut encoded,
            )
        };
        encoded.truncate(written);

        let mut decoded = vec![MaybeUninit::<Vec4u8>::uninit(); self.bh * self.stride_px];
        // SAFETY: `decoded` has `bh * stride_px` slots, `tmpl_ptr` is disjoint,
        // `mask` and `encoded` came straight from `encode_sc_band::<false>`.
        let consumed = unsafe {
            kernel.decode_sc_band::<false>(
                &encoded,
                &mask,
                decoded.as_mut_ptr(),
                self.stride_px,
                self.tw,
                self.bh,
                self.pad_h,
                tmpl_ptr,
                self.solid_rgb,
            )
        };
        assert_eq!(consumed, written);

        let mut out_px = Vec::with_capacity(self.bh * self.tw);
        for k in 0..self.bh {
            for x in 0..self.tw {
                // SAFETY: `decode_sc_band_subtmpl` initialized every pixel in `[0..bh) x [0..tw)`.
                out_px.push(unsafe { decoded[k * self.stride_px + x].assume_init() });
            }
        }
        (sel, eq, mask, encoded, out_px)
    }
}

#[test]
fn test_band_reprow_simd_kernels_match_scalar_across_all_tiers() {
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let widths: &[usize] = if cfg!(miri) {
        &[2, 5, 8, 17, 33]
    } else {
        &[
            2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 63, 64, 65,
        ]
    };
    let bh_pad_cases: &[(usize, usize)] = if cfg!(miri) {
        &[(1, 1), (5, 8), (13, 16)]
    } else {
        &[(1, 1), (3, 7), (8, 8), (9, 16), (17, 24), (48, 48)]
    };

    for &tw in widths {
        for &(bh, pad_h) in bh_pad_cases {
            let stride_px = tw + 5; // Deliberately odd non-compact stride.
            let solid_rgb = [250u8, 248, 244];
            let mut tmpl = Vec::with_capacity(tw);
            for x in 0..tw {
                let v = make_lcg_u32(&mut seed);
                tmpl.push(Vec4u8(
                    if x % 3 == 0 { solid_rgb[0] } else { v as u8 },
                    if x % 3 == 0 {
                        solid_rgb[1]
                    } else {
                        (v >> 8) as u8
                    },
                    if x % 3 == 0 {
                        solid_rgb[2]
                    } else {
                        (v >> 16) as u8
                    },
                    (v >> 24) as u8, // Non-0xFF alpha/X byte must be ignored.
                ));
            }
            let mut r0 = tmpl.clone();
            let mut r1 = tmpl.clone();
            // Flip alpha on every pixel of r1 to verify `rows_eq_rgb` ignores byte 3.
            for px in &mut r1 {
                px.3 ^= 0x55;
            }

            // Build a band with mix of blank (== tmpl) and active columns.
            let mut band = vec![Vec4u8(0xDE, 0xAD, 0xBE, 0xEF); bh * stride_px];
            for k in 0..bh {
                for x in 0..tw {
                    let blank_col = (x % 5) == 0 || (8..16).contains(&x);
                    let px = if blank_col {
                        let mut p = tmpl[x];
                        p.3 = ((k * 37 + x * 11) & 0xFF) as u8;
                        p
                    } else {
                        let v = make_lcg_u32(&mut seed);
                        Vec4u8(v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8)
                    };
                    band[k * stride_px + x] = px;
                }
            }

            // Also mutate one RGB byte in r1 on half the cases so `rows_eq_rgb` tests both true & false.
            let expect_eq = (tw + bh) % 2 == 0;
            if !expect_eq {
                r1[tw - 1].1 = r1[tw - 1].1.wrapping_add(1);
                r0[tw / 2].2 = r0[tw / 2].2.wrapping_add(30);
            }

            for use_tmpl in [true, false] {
                let tmpl_opt = use_tmpl.then_some(tmpl.as_slice());
                let (ref_sel, ref_eq, ref_mask, ref_enc, ref_dec) = CrossTierParityCheck {
                    r0: &r0,
                    r1: &r1,
                    band: &band,
                    stride_px,
                    tw,
                    bh,
                    pad_h,
                    tmpl: tmpl_opt,
                    solid_rgb,
                }
                .call(ScalarKernel);
                assert_eq!(ref_eq, expect_eq);

                // Verify decoded pixels match original RGB with A = 0xFF.
                for k in 0..bh {
                    for x in 0..tw {
                        let orig = band[k * stride_px + x];
                        assert_eq!(
                            ref_dec[k * tw + x],
                            Vec4u8(orig.0, orig.1, orig.2, 0xFF),
                            "scalar roundtrip mismatch tw={tw} bh={bh} pad_h={pad_h} use_tmpl={use_tmpl}"
                        );
                    }
                }
                // Trailing unused mask bits must be zero.
                if tw & 7 != 0 {
                    assert_eq!(ref_mask[ref_mask.len() - 1] >> (tw & 7), 0);
                }

                for tier in Tier::supported_tiers() {
                    let (sel, eq, mask, enc, dec) = tier.dispatch(CrossTierParityCheck {
                        r0: &r0,
                        r1: &r1,
                        band: &band,
                        stride_px,
                        tw,
                        bh,
                        pad_h,
                        tmpl: tmpl_opt,
                        solid_rgb,
                    });
                    assert_eq!(
                        sel,
                        ref_sel,
                        "sel_s8 mismatch tier={} tw={tw}",
                        tier.label()
                    );
                    assert_eq!(
                        eq,
                        ref_eq,
                        "rows_eq_rgb mismatch tier={} tw={tw}",
                        tier.label()
                    );
                    assert_eq!(
                        mask,
                        ref_mask,
                        "mask mismatch tier={} tw={tw} bh={bh} use_tmpl={use_tmpl}",
                        tier.label()
                    );
                    assert_eq!(
                        enc,
                        ref_enc,
                        "encoded mismatch tier={} tw={tw} bh={bh} use_tmpl={use_tmpl}",
                        tier.label()
                    );
                    assert_eq!(
                        dec,
                        ref_dec,
                        "decoded mismatch tier={} tw={tw} bh={bh} use_tmpl={use_tmpl}",
                        tier.label()
                    );
                }
            }
        }
    }
}

struct DictSimdParityCheck<'a> {
    r0: &'a [Vec4u8],
    r1: &'a [Vec4u8],
    band: &'a [Vec4u8],
    stride_px: usize,
    tw: usize,
    bh: usize,
    pad_h: usize,
    tmpl: Option<&'a [Vec4u8]>,
    dict_bg: [u8; 3],
    bounds: &'a [u16; TILE_H],
    bound_bh: usize,
    sx: u16,
    allow_stream: bool,
}

impl WithRowKernel for DictSimdParityCheck<'_> {
    type Output = (
        u16,
        u16,
        [u64; 4],
        [u64; 4],
        Vec<u8>,
        Vec<Vec4u8>,
        Vec<u8>,
        Vec<u8>,
        Vec<Vec4u8>,
    );

    fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
        // SAFETY: Test slices have exact length `tw`.
        let first_diff =
            unsafe { kernel.row_first_diff_x_rgb(self.r0.as_ptr(), self.r1.as_ptr(), self.tw) };
        // SAFETY: Test slices have exact length `tw`.
        let last_diff =
            unsafe { kernel.row_last_diff_end_rgb(self.r0.as_ptr(), self.r1.as_ptr(), self.tw) };
        let left_rep = kernel.build_side_rep_words::<true>(self.bounds, self.bound_bh, self.sx);
        let right_rep = kernel.build_side_rep_words::<false>(self.bounds, self.bound_bh, self.sx);

        let sg_dict = subgreen_fwd_rgb(self.dict_bg[0], self.dict_bg[1], self.dict_bg[2]);
        let mut row_bgr = vec![0xAAu8; self.tw * 3];
        let r0_ptr = self.r0.as_ptr();
        // SAFETY: `self.r0` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&r0_ptr, self.tw) };
        kernel.bgra_to_subgreen_bgr3_subbg(bp, &mut row_bgr, sg_dict);

        #[repr(C, align(64))]
        #[derive(Copy, Clone)]
        struct Align64Vec4([MaybeUninit<Vec4u8>; 16]);
        let mut aligned_row =
            vec![
                Align64Vec4([MaybeUninit::new(Vec4u8(0x5A, 0x5A, 0x5A, 0x5A)); 16]);
                self.tw.div_ceil(16)
            ];
        // SAFETY: `Align64Vec4` is `#[repr(C, align(64))]` over `[MaybeUninit<Vec4u8>; 16]`
        // with no padding, and `aligned_row.len() * 16 >= self.tw`.
        let dst_row_uninit = unsafe {
            std::slice::from_raw_parts_mut(
                aligned_row.as_mut_ptr().cast::<MaybeUninit<Vec4u8>>(),
                self.tw,
            )
        };
        if self.allow_stream && self.tw.is_multiple_of(16) {
            // SAFETY: `aligned_row` is 64-byte aligned and `tw % 16 == 0`.
            unsafe {
                kernel.subgreen_bgr3_addbg_to_bgra::<true>(&row_bgr, sg_dict, dst_row_uninit);
            }
            kernel.fence_stream();
        } else {
            // SAFETY: `STREAM = false` requires no extra alignment.
            unsafe {
                kernel.subgreen_bgr3_addbg_to_bgra::<false>(&row_bgr, sg_dict, dst_row_uninit);
            }
        }
        let mut dec_row = Vec::with_capacity(self.tw);
        for slot in dst_row_uninit {
            // SAFETY: `subgreen_bgr3_addbg_to_bgra` initialized every element.
            dec_row.push(unsafe { slot.assume_init() });
        }

        let mut mask = vec![0xAAu8; self.tw.div_ceil(8)];
        let mut encoded = vec![0xCCu8; self.tw * self.pad_h * 3];
        let tmpl_ptr = self.tmpl.map(<[Vec4u8]>::as_ptr);
        // SAFETY: Buffers sized to exact contract.
        let written = unsafe {
            kernel.encode_sc_band::<true>(
                self.band.as_ptr(),
                self.stride_px,
                self.tw,
                self.bh,
                self.pad_h,
                tmpl_ptr,
                self.dict_bg,
                &mut mask,
                &mut encoded,
            )
        };
        encoded.truncate(written);

        let mut decoded = vec![MaybeUninit::<Vec4u8>::uninit(); self.bh * self.stride_px];
        // SAFETY: `decoded` has `bh * stride_px` slots, `tmpl_ptr` is disjoint,
        // `mask` and `encoded` came directly from `encode_sc_band::<true>`.
        let consumed = unsafe {
            kernel.decode_sc_band::<true>(
                &encoded,
                &mask,
                decoded.as_mut_ptr(),
                self.stride_px,
                self.tw,
                self.bh,
                self.pad_h,
                tmpl_ptr,
                self.dict_bg,
            )
        };
        assert_eq!(consumed, written);

        let mut out_px = Vec::with_capacity(self.bh * self.tw);
        for k in 0..self.bh {
            for x in 0..self.tw {
                // SAFETY: `decode_sc_band::<true>` initialized `[0..bh) x [0..tw)`.
                out_px.push(unsafe { decoded[k * self.stride_px + x].assume_init() });
            }
        }
        (
            first_diff, last_diff, left_rep, right_rep, row_bgr, dec_row, mask, encoded, out_px,
        )
    }
}

#[test]
fn test_band_reprow_dict_and_xsplit_simd_kernels_match_scalar_across_all_tiers() {
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let widths: &[usize] = if cfg!(miri) {
        &[1, 4, 7, 16, 33]
    } else {
        &[
            1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65,
        ]
    };
    let bh_pad_cases: &[(usize, usize)] = if cfg!(miri) {
        &[(1, 1), (5, 8), (11, 16)]
    } else {
        &[(1, 1), (3, 7), (8, 8), (11, 16), (17, 24), (32, 48)]
    };

    // Exercise unsigned u16 boundary values including >= 0x8000 (tests signed bias in SSSE3).
    let mut bounds = [0u16; TILE_H];
    let special_vals: [u16; 12] = [0, 1, 31, 32, 33, 127, 128, 255, 256, 0x7FFF, 0x8000, 0xFFFF];
    for (i, slot) in bounds.iter_mut().enumerate() {
        *slot = if i < special_vals.len() {
            special_vals[i]
        } else {
            (make_lcg_u32(&mut seed) & 0xFFFF) as u16
        };
    }

    let dict_bg = [30u8, 34, 42];
    for (w_idx, &tw) in widths.iter().enumerate() {
        for &(bh, pad_h) in bh_pad_cases {
            let stride_px = tw + 3;
            let mut tmpl = Vec::with_capacity(tw);
            for x in 0..tw {
                let v = make_lcg_u32(&mut seed);
                // Mix columns matching `dict_bg` (zero pad) and differing from `dict_bg`
                // (exercising non-zero `pad_col_3b_*` when `pad_h > bh`).
                tmpl.push(if x % 3 == 0 {
                    Vec4u8(dict_bg[0], dict_bg[1], dict_bg[2], (v >> 24) as u8)
                } else {
                    Vec4u8(v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8)
                });
            }

            // Build `r0`/`r1` covering identical rows (alpha-only diff), first-col diff,
            // last-col diff, and middle-span diff.
            let r0 = tmpl.clone();
            let mut r1 = tmpl.clone();
            for px in &mut r1 {
                px.3 ^= 0xA5;
            }
            match w_idx % 4 {
                0 => {}, // identical RGB, differing alpha -> first_diff == tw, last_diff == 0
                1 => {
                    r1[0].0 = r1[0].0.wrapping_add(1);
                },
                2 => {
                    r1[tw - 1].2 = r1[tw - 1].2.wrapping_add(1);
                },
                _ => {
                    r1[tw / 3].1 = r1[tw / 3].1.wrapping_add(7);
                    r1[(2 * tw) / 3].0 = r1[(2 * tw) / 3].0.wrapping_add(13);
                },
            }

            let mut band = vec![Vec4u8(0xDE, 0xAD, 0xBE, 0xEF); bh * stride_px];
            for k in 0..bh {
                for x in 0..tw {
                    let blank_col = (x % 4) == 0;
                    band[k * stride_px + x] = if blank_col {
                        let mut p = tmpl[x];
                        p.3 = ((k * 19 + x * 7) & 0xFF) as u8;
                        p
                    } else {
                        let v = make_lcg_u32(&mut seed);
                        Vec4u8(v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8)
                    };
                }
            }

            let bound_bh = match (w_idx + bh) % 5 {
                0 => 1,
                1 => 63,
                2 => 64,
                3 => 129,
                _ => TILE_H,
            };
            let sx = special_vals[(w_idx + pad_h) % special_vals.len()];

            for use_tmpl in [true, false] {
                for allow_stream in [false, true] {
                    if allow_stream && !tw.is_multiple_of(16) {
                        continue;
                    }
                    let tmpl_opt = use_tmpl.then_some(tmpl.as_slice());
                    let ref_out = DictSimdParityCheck {
                        r0: &r0,
                        r1: &r1,
                        band: &band,
                        stride_px,
                        tw,
                        bh,
                        pad_h,
                        tmpl: tmpl_opt,
                        dict_bg,
                        bounds: &bounds,
                        bound_bh,
                        sx,
                        allow_stream,
                    }
                    .call(ScalarKernel);

                    // Verify scalar roundtrip on both row subbg/addbg and _SC band.
                    for (x, (&actual, &orig)) in ref_out.5.iter().zip(&r0).enumerate().take(tw) {
                        assert_eq!(
                            actual,
                            Vec4u8(orig.0, orig.1, orig.2, 0xFF),
                            "subbg/addbg roundtrip mismatch tw={tw} x={x}"
                        );
                    }
                    for k in 0..bh {
                        for x in 0..tw {
                            let orig = band[k * stride_px + x];
                            assert_eq!(
                                ref_out.8[k * tw + x],
                                Vec4u8(orig.0, orig.1, orig.2, 0xFF),
                                "dict _SC scalar roundtrip mismatch tw={tw} bh={bh} pad_h={pad_h}"
                            );
                        }
                    }

                    for tier in Tier::supported_tiers() {
                        let got = tier.dispatch(DictSimdParityCheck {
                            r0: &r0,
                            r1: &r1,
                            band: &band,
                            stride_px,
                            tw,
                            bh,
                            pad_h,
                            tmpl: tmpl_opt,
                            dict_bg,
                            bounds: &bounds,
                            bound_bh,
                            sx,
                            allow_stream,
                        });
                        assert_eq!(got.0, ref_out.0, "first_diff tier={} tw={tw}", tier.label());
                        assert_eq!(got.1, ref_out.1, "last_diff tier={} tw={tw}", tier.label());
                        assert_eq!(
                            got.2,
                            ref_out.2,
                            "left_rep tier={} bound_bh={bound_bh} sx={sx}",
                            tier.label()
                        );
                        assert_eq!(
                            got.3,
                            ref_out.3,
                            "right_rep tier={} bound_bh={bound_bh} sx={sx}",
                            tier.label()
                        );
                        assert_eq!(got.4, ref_out.4, "subbg_bgr3 tier={} tw={tw}", tier.label());
                        assert_eq!(
                            got.5,
                            ref_out.5,
                            "addbg_bgra tier={} tw={tw} stream={allow_stream}",
                            tier.label()
                        );
                        assert_eq!(got.6, ref_out.6, "dict mask tier={} tw={tw}", tier.label());
                        assert_eq!(
                            got.7,
                            ref_out.7,
                            "dict enc tier={} tw={tw} bh={bh} pad_h={pad_h} use_tmpl={use_tmpl}",
                            tier.label()
                        );
                        assert_eq!(got.8, ref_out.8, "dict dec tier={} tw={tw}", tier.label());
                    }
                }
            }
        }
    }
}

/// Pure-safe Miri-friendly roundtrip exercising `BandRepRow` encode + decode +
/// wire framing across opaque `Xrgb8888`, translucent `Argb8888`, odd strides,
/// `PAD_TOP_MAX24`, `BigRow` (`h > 48`), all-repeat rows, and zero-repeat
/// `fallback_bg` tiles without calling libzstd FFI.
#[test]
fn test_band_reprow_uncompressed_roundtrip_and_malformed_wire_miri_safe() {
    let cases: &[(usize, usize, usize, u8)] = &[
        (1, 1, 1, 0),     // tiny 1x1 fallback_bg
        (7, 9, 11, 1),    // odd width + odd stride + small bands
        (17, 15, 21, 2),  // zero repeated rows <= 48 (fallback_bg)
        (17, 50, 19, 3),  // BigRow (h > 48) + odd width
        (16, 12, 16, 4),  // all-repeat rows (0 active bands, STREAM-eligible)
        (16, 12, 16, 5),  // leading active band y0=0 + preloaded_next_tmpl (STREAM-eligible)
        (32, 52, 32, 3),  // BigRow (STREAM-eligible)
        (272, 6, 272, 1), // tw > TILE_W wide thin strip (STREAM-eligible)
    ];

    for &(tw, th, stride_px, kind) in cases {
        for has_alpha in [false, true] {
            let mut src = vec![Vec4u8(0xAA, 0xBB, 0xCC, 0xDD); th * stride_px];
            let bg = Vec4u8(245, 247, 250, if has_alpha { 200 } else { 0x11 });
            for y in 0..th {
                for x in 0..tw {
                    let px = match kind {
                        4 => Vec4u8((x * 13) as u8, (x * 7) as u8, (x * 3) as u8, 0xFF),
                        5 if y == 3 || y == 4 || y == 10 || y == 11 => bg,
                        2 | 3 => Vec4u8(
                            (y * 19 + x * 5) as u8,
                            (y * 7 + x * 11) as u8,
                            (y * 3 + x * 17) as u8,
                            if has_alpha {
                                (120 + (y + x) % 100) as u8
                            } else {
                                0x33
                            },
                        ),
                        _ if y == 0 || y == 1 || y == 5 || y == 6 => bg,
                        _ => Vec4u8(
                            if x % 3 == 0 {
                                bg.0
                            } else {
                                (20 + y * 23 + x * 9) as u8
                            },
                            if x % 3 == 0 {
                                bg.1
                            } else {
                                (30 + y * 13 + x * 5) as u8
                            },
                            if x % 3 == 0 {
                                bg.2
                            } else {
                                (40 + y * 7 + x * 17) as u8
                            },
                            if has_alpha {
                                (150 + (x * 7) % 90) as u8
                            } else {
                                0x22
                            },
                        ),
                    };
                    src[y * stride_px + x] = px;
                }
            }

            let src_ptr = src.as_ptr();
            // SAFETY: `src` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&src_ptr, src.len()) };
            let img = ImagePointer::new(bp, tw, th, stride_px);
            let rect = TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            };

            // Build uncompressed `BandRepRow` payload directly using the active
            // tier's SIMD kernels (no libzstd FFI so this runs under Miri).
            let tier = Tier::detect();
            let mut rep_words = [0u64; 4];
            for ry in 1..th {
                let eq = tier.dispatch(RowsEqHelper {
                    a: img.row_ptr(ry),
                    b: img.row_ptr(ry - 1),
                    tw,
                });
                if eq {
                    rep_words[ry >> 6] |= 1u64 << (ry & 63);
                }
            }
            let plan = BandRepRowPlan::from_rep_words(tw, th, rep_words);
            let fallback_bg = plan
                .needs_fallback_bg
                .then(|| find_dominant_bg_sobol64(img, rect));
            let solid_rgb = fallback_bg.unwrap_or([0, 0, 0]);
            let mut stream = vec![0u8; plan.max_stream_len];
            let used = tier.dispatch(EncodeRawStreamHelper {
                img,
                plan: &plan,
                solid_rgb,
                out: &mut stream,
            });
            stream.truncate(used);

            let alpha = if has_alpha {
                // Build exact Sub1/Up filtered alpha plane.
                let mut filt_a = vec![0u8; tw * th];
                for y in 0..th {
                    for x in 0..tw {
                        let a = src[y * stride_px + x].3;
                        filt_a[y * tw + x] = if y == 0 {
                            if x == 0 {
                                a
                            } else {
                                a.wrapping_sub(src[x - 1].3)
                            }
                        } else {
                            a.wrapping_sub(src[(y - 1) * stride_px + x].3)
                        };
                    }
                }
                AlphaChannel::Uncompressed(filt_a)
            } else {
                AlphaChannel::Omitted
            };

            let payload = LeafPayload::BandRepRow {
                dict_id: 0,
                is_rep: plan.to_is_rep_bytes(th),
                fallback_bg,
                color: EncodedBytes::Uncompressed(stream),
                alpha,
            };

            let LeafPayload::BandRepRow {
                dict_id: _,
                is_rep,
                fallback_bg,
                color,
                alpha,
            } = &payload
            else {
                unreachable!();
            };

            // Decode both cached (odd unaligned stride) and streaming (64-byte aligned when `tw % 16 == 0`).
            for allow_stream in [false, true] {
                let dst_stride = if allow_stream {
                    tw.next_multiple_of(16)
                } else {
                    tw + 3
                };
                #[repr(C, align(64))]
                #[derive(Copy, Clone)]
                struct Align64Vec4([MaybeUninit<Vec4u8>; 16]);
                let mut aligned_raw =
                    vec![
                        Align64Vec4([MaybeUninit::new(Vec4u8(0xA5, 0xA5, 0xA5, 0xA5)); 16]);
                        (th * dst_stride).div_ceil(16)
                    ];
                // SAFETY: `Align64Vec4` is `#[repr(C, align(64))]` over `[MaybeUninit<Vec4u8>; 16]`
                // with no padding, and `aligned_raw.len() * 16 >= th * dst_stride`.
                let dst_buf = unsafe {
                    std::slice::from_raw_parts_mut(
                        aligned_raw.as_mut_ptr().cast::<MaybeUninit<Vec4u8>>(),
                        th * dst_stride,
                    )
                };
                let mut dec_state = DecompressorWorkerState::new(0).unwrap();
                let dst_img = DisjointImageMut::from_slice(dst_buf, dst_stride);
                // SAFETY: `dst_img` covers `th` rows of `dst_stride >= tw` pixels.
                let dst_view = unsafe { dst_img.tile_mut(0, 0, tw, th) };
                let streamed = if has_alpha {
                    unfilter_band_reprow_leaf_with_dict::<true>(
                        tier,
                        allow_stream,
                        is_rep,
                        *fallback_bg,
                        None,
                        color,
                        alpha,
                        dst_view,
                        &mut dec_state,
                    )
                    .unwrap()
                } else {
                    unfilter_band_reprow_leaf_with_dict::<false>(
                        tier,
                        allow_stream,
                        is_rep,
                        *fallback_bg,
                        None,
                        color,
                        alpha,
                        dst_view,
                        &mut dec_state,
                    )
                    .unwrap()
                };
                if streamed {
                    tier.dispatch(FenceStreamHelper);
                }
                let expect_stream =
                    allow_stream && !has_alpha && tier.stream_align() > 1 && tw.is_multiple_of(16);
                assert_eq!(streamed, expect_stream, "kind={kind} alpha={has_alpha}");

                for y in 0..th {
                    for x in 0..tw {
                        // SAFETY: `unfilter_band_reprow_leaf` initialized all `tw * th` pixels.
                        let got = unsafe { dst_buf[y * dst_stride + x].assume_init() };
                        let orig = src[y * stride_px + x];
                        let exp = Vec4u8(
                            orig.0,
                            orig.1,
                            orig.2,
                            if has_alpha { orig.3 } else { 0xFF },
                        );
                        assert_eq!(
                            got, exp,
                            "pixel mismatch kind={kind} alpha={has_alpha} stream={allow_stream} ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    // Negative wire validation tests: malformed untrusted inputs must return Err, never panic.
    assert!(BandRepRowPlan::from_wire_bytes(16, TILE_H + 1, &[0u8; 33]).is_err());
    assert!(BandRepRowPlan::from_wire_bytes(16, 8, &[0x01]).is_err()); // bit 0 set
    assert!(BandRepRowPlan::from_wire_bytes(16, 5, &[0x20]).is_err()); // trailing bit set
    assert!(BandRepRowPlan::from_wire_bytes(16, 9, &[0x00]).is_err()); // wrong len

    // Corrupt column mask trailing bit & truncated stream rejected cleanly by decoder.
    let mut dst_buf = vec![MaybeUninit::<Vec4u8>::uninit(); 7 * 9];
    let mut dec_state = DecompressorWorkerState::new(0).unwrap();
    let dst_img = DisjointImageMut::from_slice(&mut dst_buf, 7);
    // 1x small band (all 9 rows active -> fallback_bg needed), tw=7 -> mask has 1 unused top bit (0x80).
    let bad_mask_stream = vec![0x80u8]; // bit 7 invalid for tw=7
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            Tier::detect(),
            false,
            &[0u8, 0u8],
            Some([0, 0, 0]),
            None,
            &EncodedBytes::Uncompressed(bad_mask_stream),
            &AlphaChannel::Omitted,
            // SAFETY: `dst_img` covers 9 rows of stride 7.
            unsafe { dst_img.tile_mut(0, 0, 7, 9) },
            &mut dec_state,
        )
        .is_err()
    );
    // Wrong fallback_bg presence rejected.
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            Tier::detect(),
            false,
            &[0u8, 0u8],
            None,
            None,
            &EncodedBytes::Uncompressed(vec![0x7Fu8]),
            &AlphaChannel::Omitted,
            // SAFETY: `dst_img` covers 9 rows of stride 7.
            unsafe { dst_img.tile_mut(0, 0, 7, 9) },
            &mut dec_state,
        )
        .is_err()
    );
    // Truncated stream (active cols declared in mask, 0 data bytes) rejected.
    assert!(
        unfilter_band_reprow_leaf_with_dict::<false>(
            Tier::detect(),
            false,
            &[0u8, 0u8],
            Some([0, 0, 0]),
            None,
            &EncodedBytes::Uncompressed(vec![0x00u8]),
            &AlphaChannel::Omitted,
            // SAFETY: `dst_img` covers 9 rows of stride 7.
            unsafe { dst_img.tile_mut(0, 0, 7, 9) },
            &mut dec_state,
        )
        .is_err()
    );
}

struct FenceStreamHelper;

impl WithRowKernel for FenceStreamHelper {
    type Output = ();

    fn call<K: RowKernel>(self, kernel: K) {
        kernel.fence_stream();
    }
}

struct RowsEqHelper {
    a: *const Vec4u8,
    b: *const Vec4u8,
    tw: usize,
}

impl WithRowKernel for RowsEqHelper {
    type Output = bool;

    fn call<K: RowKernel>(self, kernel: K) -> bool {
        // SAFETY: Caller passes valid row pointers of length `tw`.
        unsafe { kernel.rows_eq_rgb(self.a, self.b, self.tw) }
    }
}

struct EncodeRawStreamHelper<'a> {
    img: ImagePointer<'a, Vec4u8>,
    plan: &'a BandRepRowPlan,
    solid_rgb: [u8; 3],
    out: &'a mut [u8],
}

impl WithRowKernel for EncodeRawStreamHelper<'_> {
    type Output = usize;

    fn call<K: RowKernel>(self, kernel: K) -> usize {
        let tw = self.img.width();
        let th = self.img.height();
        let stride_px = self.img.stride();
        let row_b = tw * 3;
        let mut sp = 0usize;
        for (wi, &word) in self.plan.tmpl_words.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let ry = wi * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                kernel.bgra_to_subgreen_bgr3::<false>(
                    self.img.sub_row(ry, 0, tw),
                    &mut self.out[sp..sp + row_b],
                    &mut [],
                );
                sp += row_b;
            }
        }
        let mask_bytes = tw.div_ceil(8);
        let masks_start = sp;
        sp += self.plan.n_small * mask_bytes;
        let mut small_idx = 0usize;
        for &b in self.plan.bands() {
            let by0 = b.y0 as usize;
            let bh = b.h as usize;
            if bh > BAND_REPROW_BIGROW_MAX_H {
                for k in 0..bh {
                    kernel.bgra_to_subgreen_bgr3::<false>(
                        self.img.sub_row(by0 + k, 0, tw),
                        &mut self.out[sp..sp + row_b],
                        &mut [],
                    );
                    sp += row_b;
                }
                continue;
            }
            let tmpl_row = if by0 > 0 {
                Some(self.img.row_ptr(by0 - 1))
            } else if by0 + bh < th {
                Some(self.img.row_ptr(by0 + bh))
            } else {
                None
            };
            let (head, tail) = self.out.split_at_mut(sp);
            let band_mask = &mut head
                [masks_start + small_idx * mask_bytes..masks_start + (small_idx + 1) * mask_bytes];
            // SAFETY: Test image and output buffers satisfy all preconditions.
            let written = unsafe {
                kernel.encode_sc_band::<false>(
                    self.img.row_ptr(by0),
                    stride_px,
                    tw,
                    bh,
                    b.pad_h as usize,
                    tmpl_row,
                    self.solid_rgb,
                    band_mask,
                    tail,
                )
            };
            sp += written;
            small_idx += 1;
        }
        sp
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_band_reprow_full_zstd_pipeline_and_sel_s8_trigger() {
    // Construct a 256x256 synthetic ClearType text tile (> 256 unique colors)
    // that triggers `Sel_S8` and emits `LeafPayload::BandRepRow`, plus a smooth
    // photo tile that must NOT trigger `Sel_S8`.
    let w = 256usize;
    let h = 256usize;
    let mut text = vec![0u8; w * h * 4];
    for y in 0..h {
        let line_y = y % 20;
        let is_text_row = (4..16).contains(&line_y);
        for x in 0..w {
            let off = (y * w + x) * 4;
            if !is_text_row || !(16..240).contains(&x) || (x % 9) < 3 {
                text[off..off + 4].copy_from_slice(&[250, 250, 250, 0xFF]);
            } else {
                // > 256 unique sharp subpixel-antialiased colors on solid white bg.
                let b = ((x * 37 + y * 13) & 0x5F) as u8;
                let g = ((x * 23 + y * 29) & 0x5F) as u8;
                let r = ((x * 11 + y * 41) & 0x5F) as u8;
                text[off..off + 4].copy_from_slice(&[b, g, r, 0xFF]);
            }
        }
    }

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let mut frame = text.clone();
        if format == BufferFormat::Argb8888 {
            for (i, px) in frame.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                px[3] = 180u8.wrapping_add((i % 50) as u8);
            }
        }
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: (w * 4) as i32,
            format,
        };
        let p = frame.as_ptr();
        // SAFETY: `frame` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, frame.len()) };
        let tiles =
            crate::filtering::filter_and_compress(bp, meta, CompressionMode::Lossless, &mut comp);
        assert_eq!(tiles.tiles.len(), 1);
        assert!(
            matches!(
                tiles.tiles[0].payload,
                crate::format::TilePayload::Leaf(LeafPayload::BandRepRow { .. })
            ),
            "expected BandRepRow for ClearType text tile (format={format:?}), got {:?}",
            tiles.tiles[0].payload
        );

        let mut decoded = vec![0xAAu8; frame.len()];
        crate::filtering::decompress_and_unfilter(&tiles, &mut decomp, &mut decoded).unwrap();
        assert_eq!(decoded, frame, "full Zstd BandRepRow roundtrip mismatch");
    }

    // Smooth photo tile (> 256 colors, small smooth gradients) must NOT trigger `Sel_S8`.
    let mut photo = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            photo[off] = (30 + (x * 180) / w) as u8;
            photo[off + 1] = (40 + (y * 160) / h) as u8;
            photo[off + 2] = (100 + ((x + y) * 100) / (w + h)) as u8;
            photo[off + 3] = 0xFF;
        }
    }
    let p = photo.as_ptr();
    // SAFETY: `photo` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&p, photo.len()) };
    let photo_tiles = crate::filtering::filter_and_compress(
        bp,
        BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: (w * 4) as i32,
            format: BufferFormat::Xrgb8888,
        },
        CompressionMode::Lossless,
        &mut comp,
    );
    assert!(
        matches!(
            photo_tiles.tiles[0].payload,
            crate::format::TilePayload::Leaf(LeafPayload::AosZstd { .. })
        ),
        "smooth photo tile must stay on AosZstd, got {:?}",
        photo_tiles.tiles[0].payload
    );
}

#[test]
fn test_dict_stream_bigrow_only_falls_back_to_stateless_unless_xsplit() {
    use crate::filtering::band_dict::ZstdDDict;
    use crate::format::BandDictKind;
    use crate::format::BandDictMeta;

    // Under Miri, use 64x52 (`2 * BAND_REPROW_X_SPLIT_MIN_SIDE` by
    // `BAND_REPROW_BIGROW_MAX_H + 4`) so both `BigRow` and `x_split` run within
    // CI Miri budgets.
    let (tw, th) = if cfg!(miri) {
        (64usize, 52usize)
    } else {
        (128usize, 96usize)
    };
    let meta = BandDictMeta {
        dict_bg: [24, 28, 32],
        dict_pad_h: 14,
    };
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };

    // Case 1: `BigRow`-only unsplit tile (zero repeated rows anywhere on either
    // half) must return `uses_dict == false` and decode bit-exact as stateless.
    let mut unsplit = vec![Vec4u8(0, 0, 0, 0xFF); tw * th];
    for y in 0..th {
        for x in 0..tw {
            unsplit[y * tw + x] = Vec4u8(
                (y * 3 + x) as u8,
                (y * 5 + x * 2) as u8,
                (y * 7 + x * 3) as u8,
                0xFF,
            );
        }
    }
    let p_unsplit = unsplit.as_ptr();
    // SAFETY: `unsplit` outlives `bp_unsplit`.
    let bp_unsplit = unsafe { BufferPointer::new(&p_unsplit, unsplit.len()) };
    let img_unsplit = ImagePointer::new(bp_unsplit, tw, th, tw);
    let mut stream_buf = Vec::new();
    let (rep_u, len_u, uses_dict_u) = encode_band_reprow_dict_stream_with(
        arch::ScalarKernel,
        img_unsplit,
        rect,
        meta,
        &mut stream_buf,
    );
    assert!(
        !uses_dict_u,
        "unsplit BigRow-only tile must fall back to stateless (dict_id = 0)"
    );
    let plan_u = BandRepRowPlan::from_rep_words(tw, th, rep_u);
    assert_eq!(plan_u.n_small, 0);
    let is_rep_u = BandRepRowPlan::encode_is_rep_words(rep_u, th);
    let mut dst_u = vec![MaybeUninit::<Vec4u8>::uninit(); tw * th];
    let mut dec_state = DecompressorWorkerState::new(0).unwrap();
    let dst_img_u = DisjointImageMut::from_slice(&mut dst_u, tw);
    // SAFETY: `dst_img_u` covers `tw x th`.
    let dst_view_u = unsafe { dst_img_u.tile_mut(0, 0, tw, th) };
    unfilter_band_reprow_leaf_with_dict::<false>(
        Tier::detect(),
        false,
        &is_rep_u,
        None,
        None,
        &EncodedBytes::Uncompressed(stream_buf[..len_u].to_vec()),
        &AlphaChannel::Omitted,
        dst_view_u,
        &mut dec_state,
    )
    .unwrap();
    for i in 0..tw * th {
        // SAFETY: `unfilter_band_reprow_leaf_with_dict` initialized every pixel.
        assert_eq!(unsafe { dst_u[i].assume_init() }, unsplit[i]);
    }

    // Case 2: misaligned 2-pane `BigRow` (left rows repeat on odd `y`, right on
    // even `y` -> 0 full-width repeated rows, clean `x_split = 64`) must stay in
    // dict mode (`uses_dict == true`) and roundtrip bit-exact.
    let mut split = vec![Vec4u8(24, 28, 32, 0xFF); tw * th];
    for y in 0..th {
        let l_band = (y % 12) >= 2 && (y % 12) < 9;
        let r_band = ((y + 6) % 12) >= 2 && ((y + 6) % 12) < 9;
        for x in 0..tw {
            let ink = if x < tw / 2 {
                l_band && (x % 5 == 1 || x % 5 == 2)
            } else {
                r_band && (x % 7 == 2 || x % 7 == 3)
            };
            if ink {
                split[y * tw + x] = Vec4u8(
                    180u8.wrapping_add((x * 3) as u8),
                    150u8.wrapping_add((y * 5) as u8),
                    210u8.wrapping_add((x + y) as u8),
                    0xFF,
                );
            }
        }
    }
    let p_split = split.as_ptr();
    // SAFETY: `split` outlives `bp_split`.
    let bp_split = unsafe { BufferPointer::new(&p_split, split.len()) };
    let img_split = ImagePointer::new(bp_split, tw, th, tw);
    let (rep_s, len_s, uses_dict_s) = encode_band_reprow_dict_stream_with(
        arch::ScalarKernel,
        img_split,
        rect,
        meta,
        &mut stream_buf,
    );
    assert!(
        uses_dict_s,
        "split BigRow tile with misaligned panes must stay in dict mode"
    );
    let is_rep_s = BandRepRowPlan::encode_is_rep_words(rep_s, th);
    let ddict = ZstdDDict::new(&[0u8; 64], BandDictKind::RawContent).unwrap();
    let mut dst_s = vec![MaybeUninit::<Vec4u8>::uninit(); tw * th];
    let dst_img_s = DisjointImageMut::from_slice(&mut dst_s, tw);
    // SAFETY: `dst_img_s` covers `tw x th`.
    let dst_view_s = unsafe { dst_img_s.tile_mut(0, 0, tw, th) };
    unfilter_band_reprow_leaf_with_dict::<false>(
        Tier::detect(),
        false,
        &is_rep_s,
        None,
        Some((meta, &ddict)),
        &EncodedBytes::Uncompressed(stream_buf[..len_s].to_vec()),
        &AlphaChannel::Omitted,
        dst_view_s,
        &mut dec_state,
    )
    .unwrap();
    for i in 0..tw * th {
        // SAFETY: `unfilter_band_reprow_leaf_with_dict` initialized every pixel.
        assert_eq!(unsafe { dst_s[i].assume_init() }, split[i]);
    }
}

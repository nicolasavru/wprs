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

//! Compact differential `proptest!` suite comparing every host-supported
//! [`RowKernel`] implementation directly against [`ScalarKernel`] across
//! random widths (`0..=300`), random source/destination misalignments
//! (`0..=63`), stride paddings, and adversarial byte/pixel distributions,
//! while verifying prefix/suffix sentinel preservation.

use std::mem::MaybeUninit;

use proptest::prelude::Just;
use proptest::prelude::ProptestConfig;
use proptest::prelude::Strategy;
use proptest::prelude::any;
use proptest::prelude::proptest;
use proptest::prop_oneof;

use super::GuardedBytes;
use super::GuardedUninitBuf;
use super::SENTINEL_BYTE;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::PaletteKernel;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::arch;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::palette;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::view::ImagePointer;
use crate::format::TileRect;
use crate::format::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

fn test_config() -> ProptestConfig {
    ProptestConfig {
        cases: 96,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

#[derive(Copy, Clone, Debug)]
enum ByteDist {
    All(u8),
    Alternating(u8, u8),
    SparseSingleDiff {
        base: u8,
        pos_hash: usize,
        xor_mask: u8,
    },
    UniformRandom(u64),
}

#[derive(Copy, Clone, Debug)]
enum AlphaDist {
    AllOpaque,
    AllZero,
    AllConst(u8),
    NearOpaqueSingle { pos_hash: usize, val: u8 },
    Random(u64),
}

#[derive(Copy, Clone, Debug)]
enum PixelDist {
    AllByte(u8),
    Alternating(u8, u8),
    Solid {
        bgr: [u8; 3],
        alpha: AlphaDist,
    },
    NearSolidSingleDiff {
        bgr: [u8; 3],
        alpha: AlphaDist,
        pos_hash: usize,
        ch: u8,
        xor_mask: u8,
    },
    UniformRandom {
        seed: u64,
        alpha: AlphaDist,
    },
}

fn byte_dist_strategy() -> impl Strategy<Value = ByteDist> {
    prop_oneof![
        3 => prop_oneof![Just(0x00u8), Just(0x7Fu8), Just(0x80u8), Just(0xFFu8)]
            .prop_map(ByteDist::All),
        1 => any::<u8>().prop_map(ByteDist::All),
        2 => Just(ByteDist::Alternating(0x00, 0xFF)),
        1 => (any::<u8>(), any::<u8>()).prop_map(|(a, b)| ByteDist::Alternating(a, b)),
        2 => (any::<u8>(), any::<usize>(), 1u8..=0xFF)
            .prop_map(|(base, pos_hash, xor_mask)| ByteDist::SparseSingleDiff {
                base,
                pos_hash,
                xor_mask,
            }),
        4 => any::<u64>().prop_map(ByteDist::UniformRandom),
    ]
}

fn alpha_dist_strategy() -> impl Strategy<Value = AlphaDist> {
    prop_oneof![
        2 => Just(AlphaDist::AllOpaque),
        2 => Just(AlphaDist::AllZero),
        2 => prop_oneof![Just(0xFEu8), Just(0x80u8), any::<u8>()].prop_map(AlphaDist::AllConst),
        3 => (any::<usize>(), prop_oneof![Just(0xFEu8), Just(0x00u8)])
            .prop_map(|(pos_hash, val)| AlphaDist::NearOpaqueSingle { pos_hash, val }),
        3 => any::<u64>().prop_map(AlphaDist::Random),
    ]
}

fn pixel_dist_strategy() -> impl Strategy<Value = PixelDist> {
    prop_oneof![
        2 => prop_oneof![Just(0x00u8), Just(0x7Fu8), Just(0x80u8), Just(0xFFu8)]
            .prop_map(PixelDist::AllByte),
        2 => Just(PixelDist::Alternating(0x00, 0xFF)),
        2 => (any::<[u8; 3]>(), alpha_dist_strategy())
            .prop_map(|(bgr, alpha)| PixelDist::Solid { bgr, alpha }),
        3 => (
            any::<[u8; 3]>(),
            alpha_dist_strategy(),
            any::<usize>(),
            0u8..4u8,
            1u8..=0xFF,
        )
            .prop_map(|(bgr, alpha, pos_hash, ch, xor_mask)| {
                PixelDist::NearSolidSingleDiff {
                    bgr,
                    alpha,
                    pos_hash,
                    ch,
                    xor_mask,
                }
            }),
        4 => (any::<u64>(), alpha_dist_strategy())
            .prop_map(|(seed, alpha)| PixelDist::UniformRandom { seed, alpha }),
    ]
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gen_bytes(dist: ByteDist, len: usize) -> Vec<u8> {
    match dist {
        ByteDist::All(v) => vec![v; len],
        ByteDist::Alternating(a, b) => (0..len)
            .map(|i| if i.is_multiple_of(2) { a } else { b })
            .collect(),
        ByteDist::SparseSingleDiff {
            base,
            pos_hash,
            xor_mask,
        } => {
            let mut out = vec![base; len];
            if len > 0 {
                out[pos_hash % len] ^= xor_mask;
            }
            out
        },
        ByteDist::UniformRandom(mut seed) => {
            let mut out = vec![0u8; len];
            for chunk in out.chunks_mut(8) {
                let bytes = next_u64(&mut seed).to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }
            out
        },
    }
}

fn gen_alpha(dist: AlphaDist, tw: usize) -> Vec<u8> {
    match dist {
        AlphaDist::AllOpaque => vec![0xFF; tw],
        AlphaDist::AllZero => vec![0x00; tw],
        AlphaDist::AllConst(v) => vec![v; tw],
        AlphaDist::NearOpaqueSingle { pos_hash, val } => {
            let mut out = vec![0xFF; tw];
            if tw > 0 {
                out[pos_hash % tw] = val;
            }
            out
        },
        AlphaDist::Random(seed) => gen_bytes(ByteDist::UniformRandom(seed), tw),
    }
}

fn gen_pixels(dist: PixelDist, tw: usize) -> Vec<Vec4u8> {
    match dist {
        PixelDist::AllByte(v) => vec![Vec4u8(v, v, v, v); tw],
        PixelDist::Alternating(a, b) => (0..tw)
            .map(|i| {
                let even = i.is_multiple_of(2);
                let v = if even { a } else { b };
                Vec4u8(v, b ^ v, v, if even { 0xFF } else { 0x00 })
            })
            .collect(),
        PixelDist::Solid { bgr, alpha } => {
            let alphas = gen_alpha(alpha, tw);
            alphas
                .into_iter()
                .map(|a| Vec4u8(bgr[0], bgr[1], bgr[2], a))
                .collect()
        },
        PixelDist::NearSolidSingleDiff {
            bgr,
            alpha,
            pos_hash,
            ch,
            xor_mask,
        } => {
            let alphas = gen_alpha(alpha, tw);
            let mut out: Vec<Vec4u8> = alphas
                .into_iter()
                .map(|a| Vec4u8(bgr[0], bgr[1], bgr[2], a))
                .collect();
            if tw > 0 {
                let p = &mut out[pos_hash % tw];
                match ch {
                    0 => p.0 ^= xor_mask,
                    1 => p.1 ^= xor_mask,
                    2 => p.2 ^= xor_mask,
                    _ => p.3 ^= xor_mask,
                }
            }
            out
        },
        PixelDist::UniformRandom { mut seed, alpha } => {
            let alphas = gen_alpha(alpha, tw);
            alphas
                .into_iter()
                .map(|a| {
                    let w = next_u64(&mut seed);
                    Vec4u8(
                        (w & 0xFF) as u8,
                        ((w >> 8) & 0xFF) as u8,
                        ((w >> 16) & 0xFF) as u8,
                        a,
                    )
                })
                .collect()
        },
    }
}

/// Allocates a buffer whose slice `&buf[off..off + data.len()]` has exact
/// 64-byte-relative alignment `(ptr as usize) & 63 == misalign & 63`.
fn aligned_src_bytes(data: &[u8], misalign: usize) -> (Vec<u8>, usize) {
    let mut buf = vec![SENTINEL_BYTE; data.len() + 192];
    let base_align = (64 - (buf.as_ptr() as usize & 63)) & 63;
    let off = 64 + base_align + (misalign & 63);
    buf[off..off + data.len()].copy_from_slice(data);
    assert_eq!((buf[off..].as_ptr() as usize) & 63, misalign & 63);
    (buf, off)
}

fn aligned_src_pixels(data: &[Vec4u8], misalign: usize) -> (Vec<u8>, usize) {
    aligned_src_bytes(bytemuck::cast_slice(data), misalign)
}

proptest! {
    #![proptest_config(test_config())]

    #[test]
    fn proptest_aos_subgreen_and_predictors(
        tw in 0usize..=300,
        arb_len in 0usize..=300,
        src_misalign in 0usize..64,
        dst_misalign in 0usize..64,
        px0_dist in pixel_dist_strategy(),
        px1_dist in pixel_dist_strategy(),
        plane_dist in byte_dist_strategy(),
        plane_prev_dist in byte_dist_strategy(),
    ) {
        let raw0 = gen_pixels(px0_dist, tw);
        let raw1 = gen_pixels(px1_dist, tw);
        let plane0 = gen_bytes(plane_dist, arb_len);
        let plane1 = gen_bytes(plane_prev_dist, arb_len);

        let (raw0_buf, raw0_off) = aligned_src_pixels(&raw0, src_misalign);
        let (raw1_buf, raw1_off) = aligned_src_pixels(&raw1, (src_misalign + 13) & 63);
        let (pl0_buf, pl0_off) = aligned_src_bytes(&plane0, src_misalign);
        let (pl1_buf, pl1_off) = aligned_src_bytes(&plane1, (src_misalign + 7) & 63);

        let raw0_sl: &[Vec4u8] = bytemuck::cast_slice(&raw0_buf[raw0_off..raw0_off + tw * 4]);
        let raw1_sl: &[Vec4u8] = bytemuck::cast_slice(&raw1_buf[raw1_off..raw1_off + tw * 4]);
        let pl0_sl = &pl0_buf[pl0_off..pl0_off + arb_len];
        let pl1_sl = &pl1_buf[pl1_off..pl1_off + arb_len];

        let row_b = tw * 3;
        let mut bgr0_ref = vec![0u8; row_b];
        let mut alp0_ref = vec![0u8; tw];
        let mut bgr1_ref = vec![0u8; row_b];
        let mut alp1_ref = vec![0u8; tw];
        {
            let p0 = raw0_sl.as_ptr();
            let p1 = raw1_sl.as_ptr();
            // SAFETY: `raw0_sl` and `raw1_sl` remain live for this scope.
            let bp0 = unsafe { BufferPointer::new(&p0, tw) };
            let bp1 = unsafe { BufferPointer::new(&p1, tw) };
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_ref, &mut alp0_ref);
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_ref, &mut alp1_ref);
        }
        let (bgr0_buf, bgr0_off) = aligned_src_bytes(&bgr0_ref, src_misalign);
        let (bgr1_buf, bgr1_off) = aligned_src_bytes(&bgr1_ref, (src_misalign + 5) & 63);
        let bgr0_sl = &bgr0_buf[bgr0_off..bgr0_off + row_b];
        let bgr1_sl = &bgr1_buf[bgr1_off..bgr1_off + row_b];

        let mut sub_ref = vec![0u8; row_b];
        let sads_r0_ref = ScalarKernel.row_sub3_forward_and_sads(bgr0_sl, &mut sub_ref);
        let mut up_ref = vec![0u8; row_b];
        let sads_all4_ref = ScalarKernel.row_up_forward_and_sads_all4(bgr1_sl, bgr0_sl, &mut up_ref);
        let mut subup_ref = up_ref.clone();
        ScalarKernel.row_sub3_forward_in_place(&mut subup_ref);
        let mut sub3_arb_inv_ref = vec![0u8; arb_len];
        ScalarKernel.row_sub3_inverse(pl0_sl, &mut sub3_arb_inv_ref);
        let mut sub1_fwd_ref = vec![0u8; arb_len];
        ScalarKernel.row_sub1_forward(pl0_sl, &mut sub1_fwd_ref);
        let mut sub1_inv_ref = vec![0u8; arb_len];
        ScalarKernel.row_sub1_inverse(&sub1_fwd_ref, &mut sub1_inv_ref);
        let mut up1_fwd_ref = vec![0u8; arb_len];
        ScalarKernel.row_up_forward(pl1_sl, pl0_sl, &mut up1_fwd_ref);
        let mut up1_inv_ref = vec![0u8; arb_len];
        ScalarKernel.row_up_inverse(&up1_fwd_ref, pl0_sl, &mut up1_inv_ref);
        let const_ref = ScalarKernel.is_constant_plane(pl0_sl);

        struct Check<'a> {
            tier: &'static str,
            tw: usize,
            dst_misalign: usize,
            raw0_sl: &'a [Vec4u8],
            bgr0_sl: &'a [u8],
            bgr1_sl: &'a [u8],
            alp0_ref: &'a [u8],
            sads_r0_ref: (u64, u64),
            sub_ref: &'a [u8],
            sads_all4_ref: [u64; 4],
            up_ref: &'a [u8],
            subup_ref: &'a [u8],
            pl0_sl: &'a [u8],
            pl1_sl: &'a [u8],
            sub3_arb_inv_ref: &'a [u8],
            sub1_fwd_ref: &'a [u8],
            sub1_inv_ref: &'a [u8],
            up1_fwd_ref: &'a [u8],
            up1_inv_ref: &'a [u8],
            const_ref: Option<u8>,
        }

        impl WithRowKernel for Check<'_> {
            type Output = ();

            fn call<K: RowKernel>(self, kernel: K) {
                let row_b = self.tw * 3;
                let mut g0 = GuardedBytes::new();
                let mut g1 = GuardedBytes::new();

                let p0 = self.raw0_sl.as_ptr();
                // SAFETY: `self.raw0_sl` stays live for this scope.
                let bp0 = unsafe { BufferPointer::new(&p0, self.tw) };
                kernel.bgra_to_subgreen_bgr3::<true>(
                    bp0,
                    g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                    g1.prepare_filled(self.tw, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.bgr0_sl);
                assert_eq!(g1.check_guards(self.tier), self.alp0_ref);

                kernel.bgra_to_subgreen_bgr3::<false>(
                    bp0,
                    g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                    &mut [],
                );
                assert_eq!(g0.check_guards(self.tier), self.bgr0_sl);

                assert_eq!(
                    kernel.row_sub3_forward_and_sads(
                        self.bgr0_sl,
                        g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                    ),
                    self.sads_r0_ref
                );
                assert_eq!(g0.check_guards(self.tier), self.sub_ref);

                kernel.row_sub3_forward(
                    self.bgr0_sl,
                    g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.sub_ref);

                kernel.row_sub3_inverse(
                    self.sub_ref,
                    g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.bgr0_sl);

                assert_eq!(
                    kernel.row_up_forward_and_sads_all4(
                        self.bgr1_sl,
                        self.bgr0_sl,
                        g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                    ),
                    self.sads_all4_ref
                );
                assert_eq!(g0.check_guards(self.tier), self.up_ref);

                let ip = g0.prepare_from(self.up_ref, self.dst_misalign);
                kernel.row_sub3_forward_in_place(ip);
                assert_eq!(g0.check_guards(self.tier), self.subup_ref);

                kernel.row_subup3_inverse(
                    self.subup_ref,
                    self.bgr0_sl,
                    g0.prepare_filled(row_b, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.bgr1_sl);

                // Arbitrary-length byte primitives.
                let n = self.pl0_sl.len();
                kernel.row_sub3_inverse(
                    self.pl0_sl,
                    g0.prepare_filled(n, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.sub3_arb_inv_ref);

                kernel.row_sub1_forward(
                    self.pl0_sl,
                    g0.prepare_filled(n, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.sub1_fwd_ref);

                kernel.row_sub1_inverse(
                    self.sub1_fwd_ref,
                    g0.prepare_filled(n, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.sub1_inv_ref);

                kernel.row_up_forward(
                    self.pl1_sl,
                    self.pl0_sl,
                    g0.prepare_filled(n, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.up1_fwd_ref);

                kernel.row_up_inverse(
                    self.up1_fwd_ref,
                    self.pl0_sl,
                    g0.prepare_filled(n, self.dst_misalign, 0xCC),
                );
                assert_eq!(g0.check_guards(self.tier), self.up1_inv_ref);

                assert_eq!(kernel.is_constant_plane(self.pl0_sl), self.const_ref);
            }
        }

        for &tier in &arch::Tier::supported_tiers() {
            tier.dispatch(Check {
                tier: tier.label(),
                tw,
                dst_misalign,
                raw0_sl,
                bgr0_sl,
                bgr1_sl,
                alp0_ref: &alp0_ref,
                sads_r0_ref,
                sub_ref: &sub_ref,
                sads_all4_ref,
                up_ref: &up_ref,
                subup_ref: &subup_ref,
                pl0_sl,
                pl1_sl,
                sub3_arb_inv_ref: &sub3_arb_inv_ref,
                sub1_fwd_ref: &sub1_fwd_ref,
                sub1_inv_ref: &sub1_inv_ref,
                up1_fwd_ref: &up1_fwd_ref,
                up1_inv_ref: &up1_inv_ref,
                const_ref,
            });
        }
    }

    #[test]
    fn proptest_aos_unpack_fused_up_and_merge(
        tw in 0usize..=300,
        src_misalign in 0usize..64,
        dst_misalign in 0usize..64,
        const_alpha in prop_oneof![Just(0x00u8), Just(0x7Fu8), Just(0xFEu8), Just(0xFFu8), any::<u8>()],
        px0_dist in pixel_dist_strategy(),
        px1_dist in pixel_dist_strategy(),
        alpha_dist in alpha_dist_strategy(),
    ) {
        let raw0 = gen_pixels(px0_dist, tw);
        let raw1 = gen_pixels(px1_dist, tw);
        let alpha_in = gen_alpha(alpha_dist, tw);
        let row_b = tw * 3;
        let mut bgr0 = vec![0u8; row_b];
        let mut bgr1 = vec![0u8; row_b];
        let mut alp0 = vec![0u8; tw];
        let mut alp1 = vec![0u8; tw];
        {
            let p0 = raw0.as_ptr();
            let p1 = raw1.as_ptr();
            // SAFETY: `raw0` and `raw1` stay live for this scope.
            let bp0 = unsafe { BufferPointer::new(&p0, tw) };
            let bp1 = unsafe { BufferPointer::new(&p1, tw) };
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0, &mut alp0);
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1, &mut alp1);
        }
        let mut up_filt = vec![0u8; row_b];
        ScalarKernel.row_up_forward(&bgr1, &bgr0, &mut up_filt);

        let (up_buf, up_off) = aligned_src_bytes(&up_filt, src_misalign);
        let (prev_buf, prev_off) = aligned_src_bytes(&bgr0, (src_misalign + 11) & 63);
        let (bgr1_buf, bgr1_off) = aligned_src_bytes(&bgr1, (src_misalign + 17) & 63);
        let (alp1_buf, alp1_off) = aligned_src_bytes(&alp1, (src_misalign + 3) & 63);
        let (raw0_buf, raw0_off) = aligned_src_pixels(&raw0, src_misalign);
        let (ain_buf, ain_off) = aligned_src_bytes(&alpha_in, (src_misalign + 29) & 63);

        let up_sl = &up_buf[up_off..up_off + row_b];
        let prev_sl = &prev_buf[prev_off..prev_off + row_b];
        let bgr1_sl = &bgr1_buf[bgr1_off..bgr1_off + row_b];
        let alp1_sl = &alp1_buf[alp1_off..alp1_off + tw];
        let raw0_sl: &[Vec4u8] = bytemuck::cast_slice(&raw0_buf[raw0_off..raw0_off + tw * 4]);
        let ain_sl = &ain_buf[ain_off..ain_off + tw];

        let mut exp_unpack_var = GuardedUninitBuf::new();
        let mut exp_unpack_const = GuardedUninitBuf::new();
        let mut exp_merge_var = GuardedUninitBuf::new();
        let mut exp_merge_const = GuardedUninitBuf::new();
        // SAFETY: Slices have length `tw`/`row_b`; `STREAM = false` requires no alignment.
        unsafe {
            ScalarKernel.subgreen_bgr3_to_bgra::<false, false>(
                bgr1_sl,
                alp1_sl,
                0,
                exp_unpack_var.prepare_pixels(tw, 0),
            );
            ScalarKernel.subgreen_bgr3_to_bgra::<false, true>(
                bgr1_sl,
                &[],
                const_alpha,
                exp_unpack_const.prepare_pixels(tw, 0),
            );
            ScalarKernel.merge_bgrx_alpha_row::<false, false>(
                raw0_sl,
                ain_sl,
                0,
                exp_merge_var.prepare_pixels(tw, 0),
            );
            ScalarKernel.merge_bgrx_alpha_row::<false, true>(
                raw0_sl,
                &[],
                const_alpha,
                exp_merge_const.prepare_pixels(tw, 0),
            );
        }
        // SAFETY: `ScalarKernel` initialized all `tw` pixels in each buffer above.
        let unpack_var_ref = unsafe { exp_unpack_var.assume_init_pixels_and_check_guards("ref") };
        let unpack_const_ref =
            unsafe { exp_unpack_const.assume_init_pixels_and_check_guards("ref") };
        let merge_var_ref = unsafe { exp_merge_var.assume_init_pixels_and_check_guards("ref") };
        let merge_const_ref = unsafe { exp_merge_const.assume_init_pixels_and_check_guards("ref") };

        struct Check<'a> {
            tier: &'static str,
            tw: usize,
            dst_misalign: usize,
            const_alpha: u8,
            up_sl: &'a [u8],
            prev_sl: &'a [u8],
            bgr1_sl: &'a [u8],
            alp1_sl: &'a [u8],
            raw0_sl: &'a [Vec4u8],
            ain_sl: &'a [u8],
            unpack_var_ref: &'a [Vec4u8],
            unpack_const_ref: &'a [Vec4u8],
            merge_var_ref: &'a [Vec4u8],
            merge_const_ref: &'a [Vec4u8],
        }

        impl WithRowKernel for Check<'_> {
            type Output = ();

            fn call<K: RowKernel>(self, kernel: K) {
                let row_b = self.tw * 3;
                let mut g_px = GuardedUninitBuf::new();
                let mut g_dec = GuardedBytes::new();
                let mut g_ip = GuardedBytes::new();

                for (stream, misalign) in [(true, 0usize), (false, self.dst_misalign)] {
                    let do_stream = stream && K::STREAM_ALIGN > 1;

                    let dst = g_px.prepare_pixels(self.tw, misalign);
                    // SAFETY: Lengths match; `misalign == 0` guarantees 64-byte alignment for `do_stream`.
                    unsafe {
                        if do_stream {
                            kernel.subgreen_bgr3_to_bgra::<true, false>(
                                self.bgr1_sl,
                                self.alp1_sl,
                                0,
                                dst,
                            );
                        } else {
                            kernel.subgreen_bgr3_to_bgra::<false, false>(
                                self.bgr1_sl,
                                self.alp1_sl,
                                0,
                                dst,
                            );
                        }
                    }
                    kernel.fence_stream();
                    // SAFETY: `subgreen_bgr3_to_bgra` initialized all `self.tw` pixels above.
                    assert_eq!(
                        unsafe { g_px.assume_init_pixels_and_check_guards(self.tier) },
                        self.unpack_var_ref
                    );

                    let dst = g_px.prepare_pixels(self.tw, misalign);
                    // SAFETY: Lengths match; `misalign == 0` guarantees 64-byte alignment for `do_stream`.
                    unsafe {
                        if do_stream {
                            kernel.subgreen_bgr3_to_bgra::<true, true>(
                                self.bgr1_sl,
                                &[],
                                self.const_alpha,
                                dst,
                            );
                        } else {
                            kernel.subgreen_bgr3_to_bgra::<false, true>(
                                self.bgr1_sl,
                                &[],
                                self.const_alpha,
                                dst,
                            );
                        }
                    }
                    kernel.fence_stream();
                    // SAFETY: `subgreen_bgr3_to_bgra` initialized all `self.tw` pixels above.
                    assert_eq!(
                        unsafe { g_px.assume_init_pixels_and_check_guards(self.tier) },
                        self.unpack_const_ref
                    );

                    for write_dec in [false, true] {
                        let dec = g_dec.prepare_filled(row_b, self.dst_misalign, 0x77);
                        let dst = g_px.prepare_pixels(self.tw, misalign);
                        // SAFETY: Lengths match; `misalign == 0` guarantees 64-byte alignment for `do_stream`.
                        unsafe {
                            match (do_stream, write_dec) {
                                (true, true) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<true, false, true>(
                                        self.up_sl,
                                        self.prev_sl,
                                        dec,
                                        self.alp1_sl,
                                        0,
                                        dst,
                                    ),
                                (true, false) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<true, false, false>(
                                        self.up_sl,
                                        self.prev_sl,
                                        &mut [],
                                        self.alp1_sl,
                                        0,
                                        dst,
                                    ),
                                (false, true) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<false, false, true>(
                                        self.up_sl,
                                        self.prev_sl,
                                        dec,
                                        self.alp1_sl,
                                        0,
                                        dst,
                                    ),
                                (false, false) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<false, false, false>(
                                        self.up_sl,
                                        self.prev_sl,
                                        &mut [],
                                        self.alp1_sl,
                                        0,
                                        dst,
                                    ),
                            }
                        }
                        kernel.fence_stream();
                        // SAFETY: `row_up_subgreen_bgr3_to_bgra` initialized all `self.tw` pixels.
                        assert_eq!(
                            unsafe { g_px.assume_init_pixels_and_check_guards(self.tier) },
                            self.unpack_var_ref
                        );
                        let dec_checked = g_dec.check_guards(self.tier);
                        if write_dec {
                            assert_eq!(dec_checked, self.bgr1_sl);
                        } else {
                            assert!(dec_checked.iter().all(|&b| b == 0x77));
                        }

                        let dec = g_dec.prepare_filled(row_b, self.dst_misalign, 0x77);
                        let dst = g_px.prepare_pixels(self.tw, misalign);
                        // SAFETY: Lengths match; `misalign == 0` guarantees 64-byte alignment for `do_stream`.
                        unsafe {
                            match (do_stream, write_dec) {
                                (true, true) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<true, true, true>(
                                        self.up_sl,
                                        self.prev_sl,
                                        dec,
                                        &[],
                                        self.const_alpha,
                                        dst,
                                    ),
                                (true, false) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<true, true, false>(
                                        self.up_sl,
                                        self.prev_sl,
                                        &mut [],
                                        &[],
                                        self.const_alpha,
                                        dst,
                                    ),
                                (false, true) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<false, true, true>(
                                        self.up_sl,
                                        self.prev_sl,
                                        dec,
                                        &[],
                                        self.const_alpha,
                                        dst,
                                    ),
                                (false, false) => kernel
                                    .row_up_subgreen_bgr3_to_bgra::<false, true, false>(
                                        self.up_sl,
                                        self.prev_sl,
                                        &mut [],
                                        &[],
                                        self.const_alpha,
                                        dst,
                                    ),
                            }
                        }
                        kernel.fence_stream();
                        // SAFETY: `row_up_subgreen_bgr3_to_bgra` initialized all `self.tw` pixels.
                        assert_eq!(
                            unsafe { g_px.assume_init_pixels_and_check_guards(self.tier) },
                            self.unpack_const_ref
                        );
                        let dec_checked = g_dec.check_guards(self.tier);
                        if write_dec {
                            assert_eq!(dec_checked, self.bgr1_sl);
                        }
                    }

                    let dst = g_px.prepare_pixels(self.tw, misalign);
                    // SAFETY: Lengths match; `misalign == 0` guarantees 64-byte alignment for `do_stream`.
                    unsafe {
                        if do_stream {
                            kernel.merge_bgrx_alpha_row::<true, false>(
                                self.raw0_sl,
                                self.ain_sl,
                                0,
                                dst,
                            );
                        } else {
                            kernel.merge_bgrx_alpha_row::<false, false>(
                                self.raw0_sl,
                                self.ain_sl,
                                0,
                                dst,
                            );
                        }
                    }
                    kernel.fence_stream();
                    // SAFETY: `merge_bgrx_alpha_row` initialized all `self.tw` pixels above.
                    assert_eq!(
                        unsafe { g_px.assume_init_pixels_and_check_guards(self.tier) },
                        self.merge_var_ref
                    );

                    let dst = g_px.prepare_pixels(self.tw, misalign);
                    // SAFETY: Lengths match; `misalign == 0` guarantees 64-byte alignment for `do_stream`.
                    unsafe {
                        if do_stream {
                            kernel.merge_bgrx_alpha_row::<true, true>(
                                self.raw0_sl,
                                &[],
                                self.const_alpha,
                                dst,
                            );
                        } else {
                            kernel.merge_bgrx_alpha_row::<false, true>(
                                self.raw0_sl,
                                &[],
                                self.const_alpha,
                                dst,
                            );
                        }
                    }
                    kernel.fence_stream();
                    // SAFETY: `merge_bgrx_alpha_row` initialized all `self.tw` pixels above.
                    assert_eq!(
                        unsafe { g_px.assume_init_pixels_and_check_guards(self.tier) },
                        self.merge_const_ref
                    );
                }

                let ip = g_ip.prepare_pixels_from(self.raw0_sl, self.dst_misalign);
                kernel.merge_bgrx_alpha_row_in_place::<false>(ip, self.ain_sl, 0);
                assert_eq!(g_ip.check_guards_pixels(self.tier), self.merge_var_ref);

                let ip = g_ip.prepare_pixels_from(self.raw0_sl, self.dst_misalign);
                kernel.merge_bgrx_alpha_row_in_place::<true>(ip, &[], self.const_alpha);
                assert_eq!(g_ip.check_guards_pixels(self.tier), self.merge_const_ref);
            }
        }

        for &tier in &arch::Tier::supported_tiers() {
            tier.dispatch(Check {
                tier: tier.label(),
                tw,
                dst_misalign,
                const_alpha,
                up_sl,
                prev_sl,
                bgr1_sl,
                alp1_sl,
                raw0_sl,
                ain_sl,
                unpack_var_ref,
                unpack_const_ref,
                merge_var_ref,
                merge_const_ref,
            });
        }
    }

    #[test]
    fn proptest_row_diff_splat_copy_and_scan(
        tw in 0usize..=300,
        stream_len in 0usize..=300,
        src_misalign in 0usize..64,
        dst_misalign in 0usize..64,
        src_dist in pixel_dist_strategy(),
        shadow_mode in 0u8..4u8,
        shadow_dist in pixel_dist_strategy(),
        diff_pos in any::<usize>(),
        diff_ch in 0u8..4u8,
        stream_dist in byte_dist_strategy(),
        splat_px in any::<[u8; 4]>(),
    ) {
        let src_px = gen_pixels(src_dist, tw);
        let mut sh_px = match shadow_mode {
            0 => src_px.clone(),
            1 => {
                let mut v = src_px.clone();
                if tw > 0 {
                    let p = &mut v[diff_pos % tw];
                    match diff_ch {
                        0 => p.0 ^= 0x01,
                        1 => p.1 ^= 0x40,
                        2 => p.2 ^= 0x80,
                        _ => p.3 ^= 0x55,
                    }
                }
                v
            },
            2 => {
                let mut v = src_px.clone();
                for (i, p) in v.iter_mut().enumerate() {
                    if i.is_multiple_of(17) {
                        p.3 ^= 0x33;
                    }
                }
                v
            },
            _ => gen_pixels(shadow_dist, tw),
        };
        let stream_bytes = gen_bytes(stream_dist, stream_len);

        let (src_buf, src_off) = aligned_src_pixels(&src_px, src_misalign);
        let src_sl: &[Vec4u8] = bytemuck::cast_slice(&src_buf[src_off..src_off + tw * 4]);
        let (sb_buf, sb_off) = aligned_src_bytes(&stream_bytes, src_misalign);
        let sb_sl = &sb_buf[sb_off..sb_off + stream_len];

        let mut sh_ref_x = sh_px.clone();
        let mut sh_ref_a = sh_px.clone();
        let (exp_diff_x, exp_diff_a) = {
            let sp = src_sl.as_ptr();
            // SAFETY: `src_sl` remains live for this scope.
            let bp = unsafe { BufferPointer::new(&sp, tw) };
            (
                ScalarKernel.diff_and_update_row::<false>(bp, &mut sh_ref_x),
                ScalarKernel.diff_and_update_row::<true>(bp, &mut sh_ref_a),
            )
        };

        let first_w_x = src_sl
            .first()
            .map_or(0xFF00_0000, |p| u32::from_ne_bytes([p.0, p.1, p.2, 0xFF]));
        let first_w_a = src_sl
            .first()
            .map_or(0, |p| u32::from_ne_bytes([p.0, p.1, p.2, p.3]));
        let mut scan_ref_dst = vec![0u8; tw * 4];
        // SAFETY: `src_sl` is readable and `scan_ref_dst` is writable for `tw * 4` bytes.
        let (exp_scan_x, exp_scan_a) = unsafe {
            (
                ScalarKernel.copy_and_scan_row::<false>(
                    src_sl.as_ptr().cast(),
                    scan_ref_dst.as_mut_ptr(),
                    tw,
                    first_w_x,
                ),
                ScalarKernel.copy_and_scan_row::<true>(
                    src_sl.as_ptr().cast(),
                    scan_ref_dst.as_mut_ptr(),
                    tw,
                    first_w_a,
                ),
            )
        };
        let px_splat = Vec4u8(splat_px[0], splat_px[1], splat_px[2], splat_px[3]);

        // Keep mutable borrow checker happy without extra clones.
        let sh_init = &mut sh_px;

        struct Check<'a> {
            tier: &'static str,
            tw: usize,
            dst_misalign: usize,
            src_sl: &'a [Vec4u8],
            sh_init: &'a [Vec4u8],
            sh_ref_x: &'a [Vec4u8],
            sh_ref_a: &'a [Vec4u8],
            exp_diff_x: Option<(usize, usize)>,
            exp_diff_a: Option<(usize, usize)>,
            first_w_x: u32,
            first_w_a: u32,
            exp_scan_x: (bool, bool),
            exp_scan_a: (bool, bool),
            sb_sl: &'a [u8],
            px_splat: Vec4u8,
        }

        impl WithRowKernel for Check<'_> {
            type Output = ();

            fn call<K: RowKernel>(self, kernel: K) {
                let mut g_u = GuardedUninitBuf::new();
                let mut g_sh = GuardedBytes::new();

                // `diff_and_update_row::<false>` and `::<true>`
                let sp = self.src_sl.as_ptr();
                // SAFETY: `self.src_sl` stays live for this scope.
                let bp = unsafe { BufferPointer::new(&sp, self.tw) };
                let sh_x = g_sh.prepare_pixels_from(self.sh_init, self.dst_misalign);
                assert_eq!(kernel.diff_and_update_row::<false>(bp, sh_x), self.exp_diff_x);
                let got_sh_x = g_sh.check_guards_pixels(self.tier);
                // On Xrgb8888, byte 3 of unchanged pixels is unspecified across tiers;
                // compare RGB bytes on all pixels and exact pixels when clean.
                if self.exp_diff_x.is_none() {
                    assert_eq!(got_sh_x, self.sh_init);
                } else {
                    for (got, exp) in got_sh_x.iter().zip(self.sh_ref_x) {
                        assert_eq!((got.0, got.1, got.2), (exp.0, exp.1, exp.2));
                    }
                }

                let sh_a = g_sh.prepare_pixels_from(self.sh_init, self.dst_misalign);
                assert_eq!(kernel.diff_and_update_row::<true>(bp, sh_a), self.exp_diff_a);
                assert_eq!(g_sh.check_guards_pixels(self.tier), self.sh_ref_a);

                // `copy_and_scan_row::<false>` and `::<true>`
                let dst_x = g_u.prepare_bytes(self.tw * 4, self.dst_misalign);
                // SAFETY: `self.src_sl` readable, `dst_x` writable for `self.tw * 4` bytes.
                let got_sx = unsafe {
                    kernel.copy_and_scan_row::<false>(
                        self.src_sl.as_ptr().cast(),
                        dst_x.as_mut_ptr().cast(),
                        self.tw,
                        self.first_w_x,
                    )
                };
                assert_eq!(got_sx, self.exp_scan_x);
                // SAFETY: `copy_and_scan_row` initialized all `self.tw * 4` bytes above.
                assert_eq!(
                    unsafe { g_u.assume_init_bytes_and_check_guards(self.tier) },
                    bytemuck::cast_slice::<Vec4u8, u8>(self.src_sl)
                );

                let dst_a = g_u.prepare_bytes(self.tw * 4, self.dst_misalign);
                // SAFETY: `self.src_sl` readable, `dst_a` writable for `self.tw * 4` bytes.
                let got_sa = unsafe {
                    kernel.copy_and_scan_row::<true>(
                        self.src_sl.as_ptr().cast(),
                        dst_a.as_mut_ptr().cast(),
                        self.tw,
                        self.first_w_a,
                    )
                };
                assert_eq!(got_sa, self.exp_scan_a);
                // SAFETY: `copy_and_scan_row` initialized all `self.tw * 4` bytes above.
                assert_eq!(
                    unsafe { g_u.assume_init_bytes_and_check_guards(self.tier) },
                    bytemuck::cast_slice::<Vec4u8, u8>(self.src_sl)
                );

                // `splat_row` (aligned STREAM=true & unaligned STREAM=false)
                for (stream, misalign) in [(true, 0usize), (false, self.dst_misalign)] {
                    let dst = g_u.prepare_pixels(self.tw, misalign);
                    // SAFETY: `misalign == 0` guarantees 64-byte alignment for `stream`.
                    unsafe {
                        if stream && K::STREAM_ALIGN > 1 {
                            kernel.splat_row::<true>(dst, self.px_splat);
                        } else {
                            kernel.splat_row::<false>(dst, self.px_splat);
                        }
                    }
                    kernel.fence_stream();
                    // SAFETY: `splat_row` initialized all `self.tw` pixels above.
                    let got = unsafe { g_u.assume_init_pixels_and_check_guards(self.tier) };
                    assert!(got.iter().all(|&p| p == self.px_splat));
                }

                // `copy_row_stream` on 16-pixel multiple prefix
                let tw16 = self.tw & !15;
                let dst = g_u.prepare_pixels(tw16, 0);
                // SAFETY: `tw16 % 16 == 0` and `misalign == 0` guarantees 64-byte alignment.
                unsafe {
                    kernel.copy_row_stream(&self.src_sl[..tw16], dst);
                }
                kernel.fence_stream();
                // SAFETY: `copy_row_stream` initialized all `tw16` pixels above.
                assert_eq!(
                    unsafe { g_u.assume_init_pixels_and_check_guards(self.tier) },
                    &self.src_sl[..tw16]
                );

                // `copy_bytes_stream`
                let dst = g_u.prepare_bytes(self.sb_sl.len(), self.dst_misalign);
                // SAFETY: `self.sb_sl` readable and `dst` writable for `self.sb_sl.len()` bytes.
                unsafe {
                    kernel.copy_bytes_stream(
                        self.sb_sl.as_ptr(),
                        dst.as_mut_ptr().cast(),
                        self.sb_sl.len(),
                    );
                }
                kernel.fence_stream();
                // SAFETY: `copy_bytes_stream` initialized all `self.sb_sl.len()` bytes above.
                assert_eq!(
                    unsafe { g_u.assume_init_bytes_and_check_guards(self.tier) },
                    self.sb_sl
                );
            }
        }

        for &tier in &arch::Tier::supported_tiers() {
            tier.dispatch(Check {
                tier: tier.label(),
                tw,
                dst_misalign,
                src_sl,
                sh_init,
                sh_ref_x: &sh_ref_x,
                sh_ref_a: &sh_ref_a,
                exp_diff_x,
                exp_diff_a,
                first_w_x,
                first_w_a,
                exp_scan_x,
                exp_scan_a,
                sb_sl,
                px_splat,
            });
        }
    }

    #[test]
    fn proptest_scroll_strip_probes_and_score(
        curr_off in 0usize..64,
        prev_src_off in 0usize..64,
        prev_dst_off in 0usize..64,
        curr_dist in pixel_dist_strategy(),
        prev_mode in 0u8..4u8,
        prev_dist in pixel_dist_strategy(),
        ok_count in 0usize..=16,
        move_mask in any::<u16>(),
    ) {
        let curr = gen_pixels(curr_dist, 16);
        let prev_src = match prev_mode {
            0 => curr.clone(),
            1 => {
                let mut v = curr.clone();
                for px in v.iter_mut().skip(ok_count) {
                    px.0 ^= 0xFF;
                }
                v
            },
            2 => {
                let mut v = curr.clone();
                for (i, px) in v.iter_mut().enumerate() {
                    if (move_mask >> i) & 1 != 0 {
                        px.3 ^= 0x55;
                    }
                }
                v
            },
            _ => gen_pixels(prev_dist, 16),
        };
        let mut prev_dst = curr.clone();
        for (i, px) in prev_dst.iter_mut().enumerate() {
            if (move_mask >> i) & 1 != 0 {
                if i.is_multiple_of(2) {
                    px.1 ^= 0x33;
                } else {
                    px.3 ^= 0x44;
                }
            }
        }

        let (c_buf, c_off) = aligned_src_pixels(&curr, curr_off);
        let (ps_buf, ps_off) = aligned_src_pixels(&prev_src, prev_src_off);
        let (pd_buf, pd_off) = aligned_src_pixels(&prev_dst, prev_dst_off);
        let cp: &[Vec4u8] = bytemuck::cast_slice(&c_buf[c_off..c_off + 64]);
        let psp: &[Vec4u8] = bytemuck::cast_slice(&ps_buf[ps_off..ps_off + 64]);
        let pdp: &[Vec4u8] = bytemuck::cast_slice(&pd_buf[pd_off..pd_off + 64]);

        struct Check<'a> {
            cp: &'a [Vec4u8],
            psp: &'a [Vec4u8],
            pdp: &'a [Vec4u8],
        }

        impl WithRowKernel for Check<'_> {
            type Output = ();

            fn call<K: RowKernel>(self, kernel: K) {
                // SAFETY: Each slice has exactly 16 initialized `Vec4u8` pixels.
                unsafe {
                    assert_eq!(
                        kernel.probe_strip_activity::<false>(self.cp.as_ptr(), self.psp.as_ptr()),
                        ScalarKernel
                            .probe_strip_activity::<false>(self.cp.as_ptr(), self.psp.as_ptr())
                    );
                    assert_eq!(
                        kernel.probe_strip_activity::<true>(self.cp.as_ptr(), self.psp.as_ptr()),
                        ScalarKernel
                            .probe_strip_activity::<true>(self.cp.as_ptr(), self.psp.as_ptr())
                    );
                    assert_eq!(
                        kernel.probe_curr_strip_hash::<false>(self.cp.as_ptr(), self.psp.as_ptr()),
                        ScalarKernel
                            .probe_curr_strip_hash::<false>(self.cp.as_ptr(), self.psp.as_ptr())
                    );
                    assert_eq!(
                        kernel.probe_curr_strip_hash::<true>(self.cp.as_ptr(), self.psp.as_ptr()),
                        ScalarKernel
                            .probe_curr_strip_hash::<true>(self.cp.as_ptr(), self.psp.as_ptr())
                    );
                    assert_eq!(
                        kernel.hash_prev_strip_non_uniform::<false>(self.cp.as_ptr()),
                        ScalarKernel.hash_prev_strip_non_uniform::<false>(self.cp.as_ptr())
                    );
                    assert_eq!(
                        kernel.hash_prev_strip_non_uniform::<true>(self.cp.as_ptr()),
                        ScalarKernel.hash_prev_strip_non_uniform::<true>(self.cp.as_ptr())
                    );
                    assert_eq!(
                        kernel.score_strip_row::<false>(
                            self.cp.as_ptr(),
                            self.psp.as_ptr(),
                            self.pdp.as_ptr(),
                        ),
                        ScalarKernel.score_strip_row::<false>(
                            self.cp.as_ptr(),
                            self.psp.as_ptr(),
                            self.pdp.as_ptr(),
                        )
                    );
                    assert_eq!(
                        kernel.score_strip_row::<true>(
                            self.cp.as_ptr(),
                            self.psp.as_ptr(),
                            self.pdp.as_ptr(),
                        ),
                        ScalarKernel.score_strip_row::<true>(
                            self.cp.as_ptr(),
                            self.psp.as_ptr(),
                            self.pdp.as_ptr(),
                        )
                    );
                }
            }
        }

        for &tier in &arch::Tier::supported_tiers() {
            tier.dispatch(Check { cp, psp, pdp });
        }
    }

    #[test]
    fn proptest_palette_validate_pack_decode(
        tw in 0usize..=300,
        n_colors in prop_oneof![
            Just(2usize),
            Just(3),
            Just(4),
            Just(5),
            Just(15),
            Just(16),
            Just(17),
            Just(128),
            Just(255),
            Just(256),
            2usize..=256,
        ],
        idx_pos in 0usize..8,
        src_misalign in 0usize..64,
        dst_misalign in 0usize..64,
        idx_dist in byte_dist_strategy(),
        inject_bad in any::<bool>(),
        bad_pos in any::<usize>(),
    ) {
        let total_px = tw + idx_pos;
        let raw_idx = gen_bytes(idx_dist, total_px);
        let indices: Vec<u8> = raw_idx.into_iter().map(|b| (usize::from(b) % n_colors) as u8).collect();
        let packed_len = packed_palette_indices_len(total_px, n_colors);

        let (idx_buf, idx_off) = aligned_src_bytes(&indices, src_misalign);
        let idx_sl = &idx_buf[idx_off..idx_off + total_px];

        let mut packed_ref = vec![0x5Au8; packed_len];
        let packed_n_ref = ScalarKernel.pack_palette_indices(idx_sl, n_colors, &mut packed_ref);

        let mut val_vec = packed_ref.clone();
        if inject_bad && !val_vec.is_empty() {
            let idx = bad_pos % val_vec.len();
            val_vec[idx] = 0xFF;
        }
        let (val_buf, val_off) = aligned_src_bytes(&val_vec, src_misalign);
        let val_sl = &val_buf[val_off..val_off + val_vec.len()];
        let val_ref = ScalarKernel.validate_palette_indices(n_colors, val_sl);

        let (pack_buf, pack_off) = aligned_src_bytes(&packed_ref, src_misalign);
        let pack_sl = &pack_buf[pack_off..pack_off + packed_len];

        let mut pal256 = Vec::with_capacity(256 * 4);
        let mut lut8 = [0u32; MAX_PALETTE_COLORS];
        for (i, slot) in lut8.iter_mut().enumerate() {
            let px = [
                (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8,
                (i.wrapping_mul(73).wrapping_add(29) & 0xFF) as u8,
                (i.wrapping_mul(113).wrapping_add(53) & 0xFF) as u8,
                if i.is_multiple_of(3) { 0xFF } else { (i & 0xFF) as u8 },
            ];
            pal256.extend_from_slice(&px);
            *slot = u32::from_ne_bytes(px);
        }
        let c0 = Vec4u8(pal256[0], pal256[1], pal256[2], pal256[3]);
        let c1 = Vec4u8(pal256[4], pal256[5], pal256[6], pal256[7]);
        let lut2: [Vec4u8; 4] = std::array::from_fn(|i| {
            Vec4u8(
                pal256[i * 4],
                pal256[i * 4 + 1],
                pal256[i * 4 + 2],
                pal256[i * 4 + 3],
            )
        });
        let lut4 = PaletteLut4::from_bytes(true, &pal256[..16 * 4], 16);

        let mut exp_u = vec![MaybeUninit::uninit(); tw];
        // SAFETY: `pack_sl` holds `total_px == idx_pos + tw` packed indices.
        unsafe {
            if n_colors <= 2 {
                ScalarKernel.decode_palette_1bpp_row::<false>(c0, c1, pack_sl, idx_pos, &mut exp_u);
            } else if n_colors <= 4 {
                ScalarKernel.decode_palette_2bpp_row::<false>(&lut2, pack_sl, idx_pos, &mut exp_u);
            } else if n_colors <= 16 {
                ScalarKernel.decode_palette_4bpp_row::<false>(&lut4, pack_sl, idx_pos, &mut exp_u);
            } else {
                ScalarKernel.decode_palette_8bpp_row::<false>(
                    &lut8,
                    &pack_sl[idx_pos..idx_pos + tw],
                    &mut exp_u,
                );
            }
        }
        let dec_ref: Vec<Vec4u8> = exp_u
            .iter()
            .map(|m| {
                // SAFETY: `ScalarKernel::decode_palette_*bpp_row` initialized every slot.
                unsafe { m.assume_init() }
            })
            .collect();

        struct Check<'a> {
            tier: &'static str,
            tw: usize,
            n_colors: usize,
            idx_pos: usize,
            dst_misalign: usize,
            idx_sl: &'a [u8],
            packed_ref: &'a [u8],
            packed_n_ref: usize,
            val_sl: &'a [u8],
            val_ref: bool,
            pack_sl: &'a [u8],
            c0: Vec4u8,
            c1: Vec4u8,
            lut2: &'a [Vec4u8; 4],
            lut4: &'a PaletteLut4,
            lut8: &'a [u32; MAX_PALETTE_COLORS],
            dec_ref: &'a [Vec4u8],
        }

        impl WithRowKernel for Check<'_> {
            type Output = ();

            fn call<K: RowKernel>(self, kernel: K) {
                assert_eq!(
                    kernel.validate_palette_indices(self.n_colors, self.val_sl),
                    self.val_ref
                );

                let mut g_pack = GuardedBytes::new();
                let dst_pack = g_pack.prepare_filled(self.packed_ref.len(), self.dst_misalign, 0xCC);
                let got_n = kernel.pack_palette_indices(self.idx_sl, self.n_colors, dst_pack);
                assert_eq!(got_n, self.packed_n_ref);
                assert_eq!(g_pack.check_guards(self.tier), self.packed_ref);

                let mut g_dec = GuardedUninitBuf::new();
                let can_stream = K::STREAM_ALIGN > 1
                    && self.tw.is_multiple_of(16)
                    && self.idx_pos.is_multiple_of(8);
                let modes: &[(bool, usize)] = if can_stream {
                    &[(true, 0), (false, self.dst_misalign)]
                } else {
                    &[(false, self.dst_misalign)]
                };
                for &(stream, misalign) in modes {
                    let dst = g_dec.prepare_pixels(self.tw, misalign);
                    // SAFETY: `self.pack_sl` holds `self.idx_pos + self.tw` packed pixels;
                    // when `stream` is `true`, `misalign == 0`, `tw % 16 == 0`, `idx_pos % 8 == 0`.
                    unsafe {
                        if self.n_colors <= 2 {
                            if stream {
                                kernel.decode_palette_1bpp_row::<true>(
                                    self.c0, self.c1, self.pack_sl, self.idx_pos, dst,
                                );
                            } else {
                                kernel.decode_palette_1bpp_row::<false>(
                                    self.c0, self.c1, self.pack_sl, self.idx_pos, dst,
                                );
                            }
                        } else if self.n_colors <= 4 {
                            if stream {
                                kernel.decode_palette_2bpp_row::<true>(
                                    self.lut2, self.pack_sl, self.idx_pos, dst,
                                );
                            } else {
                                kernel.decode_palette_2bpp_row::<false>(
                                    self.lut2, self.pack_sl, self.idx_pos, dst,
                                );
                            }
                        } else if self.n_colors <= 16 {
                            if stream {
                                kernel.decode_palette_4bpp_row::<true>(
                                    self.lut4, self.pack_sl, self.idx_pos, dst,
                                );
                            } else {
                                kernel.decode_palette_4bpp_row::<false>(
                                    self.lut4, self.pack_sl, self.idx_pos, dst,
                                );
                            }
                        } else if stream {
                            kernel.decode_palette_8bpp_row::<true>(
                                self.lut8,
                                &self.pack_sl[self.idx_pos..self.idx_pos + self.tw],
                                dst,
                            );
                        } else {
                            kernel.decode_palette_8bpp_row::<false>(
                                self.lut8,
                                &self.pack_sl[self.idx_pos..self.idx_pos + self.tw],
                                dst,
                            );
                        }
                    }
                    if stream {
                        kernel.fence_stream();
                    }
                    // SAFETY: `decode_palette_*bpp_row` initialized all `self.tw` pixels above.
                    assert_eq!(
                        unsafe { g_dec.assume_init_pixels_and_check_guards(self.tier) },
                        self.dec_ref
                    );
                }
            }
        }

        for &tier in &arch::Tier::supported_tiers() {
            tier.dispatch(Check {
                tier: tier.label(),
                tw,
                n_colors,
                idx_pos,
                dst_misalign,
                idx_sl,
                packed_ref: &packed_ref,
                packed_n_ref,
                val_sl,
                val_ref,
                pack_sl,
                c0,
                c1,
                lut2: &lut2,
                lut4: &lut4,
                lut8: &lut8,
                dec_ref: &dec_ref,
            });
        }
    }

    #[test]
    fn proptest_bimodal_and_misra_gries(
        tw in 2usize..=300,
        th in 1usize..=8,
        stride_pad in 0usize..=15,
        src_misalign in 0usize..64,
        row_dist in pixel_dist_strategy(),
        dom_mode in 0u8..4u8,
        ovf_ry_raw in 0usize..8,
        ovf_x_raw in 0usize..300,
    ) {
        let row = gen_pixels(row_dist, tw);
        let (row_buf, row_off) = aligned_src_pixels(&row, src_misalign);
        let row_sl: &[Vec4u8] = bytemuck::cast_slice(&row_buf[row_off..row_off + tw * 4]);
        // SAFETY: `row_sl` has `tw >= 2` initialized pixels.
        let bimodal_ref = unsafe { ScalarKernel.scan_bimodal_row(row_sl.as_ptr(), tw) };

        let stride_px = tw + stride_pad;
        let ovf_ry = ovf_ry_raw % th;
        let ovf_x = ovf_x_raw % tw;
        let dom = Vec4u8(0xFA, 0xFB, 0xFC, 0xFF);
        let dom_u32 = u32::from_le_bytes([dom.0, dom.1, dom.2, 0xFF]);
        let mut frame = vec![Vec4u8(0xAA, 0xBB, 0xCC, 0xDD); stride_px * th];
        let mut suffix_px_count = 0usize;
        let mut dom_count = 0usize;
        for ry in 0..th {
            for rx in 0..tw {
                let in_suffix = ry > ovf_ry || (ry == ovf_ry && rx >= ovf_x);
                let idx = ry * tw + rx;
                let px = if in_suffix {
                    suffix_px_count += 1;
                    let make_dom = match dom_mode {
                        0 => false,
                        1 => suffix_px_count.is_multiple_of(2),
                        2 => true,
                        _ => suffix_px_count.is_multiple_of(3),
                    };
                    if make_dom {
                        dom_count += 1;
                        dom
                    } else {
                        Vec4u8((idx & 0xFF) as u8, ((idx >> 8) & 0xFF) as u8, 0x33, 0xFF)
                    }
                } else {
                    Vec4u8(0x01, 0x02, 0x03, 0xFF)
                };
                frame[ry * stride_px + rx] = px;
            }
        }
        let thresh = (suffix_px_count * 35).div_ceil(100).max(1);
        let (f_buf, f_off) = aligned_src_pixels(&frame, src_misalign);
        let f_sl: &[Vec4u8] = bytemuck::cast_slice(&f_buf[f_off..f_off + frame.len() * 4]);

        struct Check<'a> {
            #[cfg(target_arch = "x86_64")]
            tier_label: &'static str,
            tw: usize,
            th: usize,
            stride_px: usize,
            ovf_ry: usize,
            ovf_x: usize,
            row_sl: &'a [Vec4u8],
            bimodal_ref: (usize, usize, usize),
            f_sl: &'a [Vec4u8],
            suffix_px_count: usize,
            dom_u32: u32,
            dom_count: usize,
            thresh: usize,
        }

        impl WithRowKernel for Check<'_> {
            type Output = ();

            fn call<K: RowKernel>(self, kernel: K) {
                // SAFETY: `self.row_sl` has `self.tw >= 2` initialized pixels.
                let got_bm = unsafe { kernel.scan_bimodal_row(self.row_sl.as_ptr(), self.tw) };
                assert_eq!(got_bm, self.bimodal_ref);

                let fp = self.f_sl.as_ptr();
                // SAFETY: `self.f_sl` stays live for this scope.
                let bp = unsafe { BufferPointer::new(&fp, self.f_sl.len()) };
                let img = ImagePointer::new(bp, self.tw, self.th, self.stride_px);
                let suffix = palette::MgSuffix {
                    img,
                    rect: TileRect {
                        x: 0,
                        y: 0,
                        w: self.tw as u32,
                        h: self.th as u32,
                    },
                    ovf_ry: self.ovf_ry,
                    ovf_x: self.ovf_x,
                    pf_rows: false,
                };
                let mut st = palette::MgState::default();
                // SAFETY: `suffix.rect` (`tw x th` at stride `stride_px`) lies inside `img`,
                // and `tier_label` comes from `Tier::supported_tiers()`.
                #[cfg(target_arch = "x86_64")]
                let early = if matches!(self.tier_label, "avx2" | "avx512") {
                    unsafe { palette::mg_avx2::pass1(suffix, self.thresh, &mut st) }
                } else {
                    unsafe { palette::mg_pass1_scalar(suffix, self.thresh, &mut st) }
                };
                #[cfg(not(target_arch = "x86_64"))]
                let early = unsafe { palette::mg_pass1_scalar(suffix, self.thresh, &mut st) };
                if early {
                    // Only `dom_u32` can reach `thresh` when `dom_mode != 0` or `suffix_px_count <= 2`.
                    assert!(
                        self.dom_count >= self.thresh || self.suffix_px_count <= 2,
                        "unexpected early exit: dom_count={} thresh={} n={}",
                        self.dom_count,
                        self.thresh,
                        self.suffix_px_count
                    );
                } else {
                    assert!(
                        st.n0 + st.n1 <= self.suffix_px_count
                            && (self.suffix_px_count - st.n0 - st.n1).is_multiple_of(3),
                        "invalid MgState {st:?} for n={}",
                        self.suffix_px_count
                    );
                    if self.dom_count >= self.thresh {
                        assert!(
                            (st.n0 > 0 && st.c0 == self.dom_u32)
                                || (st.n1 > 0 && st.c1 == self.dom_u32),
                            "missed heavy hitter dom_count={} thresh={} st={st:?}",
                            self.dom_count,
                            self.thresh
                        );
                    }
                }
            }
        }

        for &tier in &arch::Tier::supported_tiers() {
            tier.dispatch(Check {
                #[cfg(target_arch = "x86_64")]
                tier_label: tier.label(),
                tw,
                th,
                stride_px,
                ovf_ry,
                ovf_x,
                row_sl,
                bimodal_ref,
                f_sl,
                suffix_px_count,
                dom_u32,
                dom_count,
                thresh,
            });
        }
    }
}

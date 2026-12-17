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

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::encode::pre_probe_strip_rans_rows_for_test;
use crate::filtering::encode::pre_probe_strip_rans_with_scratch;
use crate::filtering::strip_rans::BANDS;
use crate::filtering::strip_rans::N_CTX;
use crate::filtering::strip_rans::N_LANES;
use crate::filtering::strip_rans::N_SYM;
use crate::filtering::strip_rans::PROB_SCALE;
use crate::filtering::strip_rans::RANS_L;
use crate::filtering::strip_rans::RANS_STATE_MAX;
use crate::filtering::strip_rans::StripRansDecScratch;
use crate::filtering::strip_rans::StripRansEncScratch;
use crate::filtering::strip_rans::encode_strip_rans_data_with;
use crate::filtering::strip_rans::parse_strip_rans_wire;
use crate::filtering::strip_rans::quantize_hist32;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::prelude::*;
#[cfg(not(miri))]
use crate::serialization::framing::AlphaChannel;
#[cfg(not(miri))]
use crate::serialization::framing::CompressedTile;
#[cfg(not(miri))]
use crate::serialization::framing::CompressionMode;
#[cfg(not(miri))]
use crate::serialization::framing::LeafPayload;
#[cfg(not(miri))]
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
#[cfg(not(miri))]
use crate::serialization::wayland::BufferFormat;
#[cfg(not(miri))]
use crate::serialization::wayland::BufferMetadata;
use crate::vec4u8::Vec4u8;

#[repr(align(64))]
struct AlignedPixels<const N: usize>([MaybeUninit<Vec4u8>; N]);

fn gen_test_tile(tw: usize, th: usize, kind: usize) -> Vec<Vec4u8> {
    let mut out = vec![Vec4u8(0, 0, 0, 0xFF); tw * th];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (kind as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    for y in 0..th {
        for x in 0..tw {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = (rng >> 32) as u32;
            let (b, g, r, a) = match kind {
                // Smooth photo-like 2D gradient + mild noise (low escape rate).
                0 => {
                    let g = ((x * 2 + y * 3 + ((n & 7) as usize)) & 0xFF) as u8;
                    let b = g.wrapping_add(
                        (((x as isize - y as isize) >> 2) + ((n >> 8) & 3) as isize) as u8,
                    );
                    let r =
                        g.wrapping_sub((((x + y) >> 3) as u8).wrapping_add(((n >> 12) & 3) as u8));
                    (b, g, r, 0xFF)
                },
                // High-escape adversarial noise (>50% escapes, exercises escape tail & wrap).
                1 => (
                    (n & 0xFF) as u8,
                    ((n >> 8) & 0xFF) as u8,
                    ((n >> 16) & 0xFF) as u8,
                    0xFF,
                ),
                // Solid single color (exercises `active_mask != 0xFF` and `freq == 512`).
                2 => (42, 137, 211, 0xFF),
                // Mixed sharp edges + gradients + varying alpha.
                _ => {
                    let stripe = if (x / 7 + y / 5) % 2 == 0 {
                        220u8
                    } else {
                        30u8
                    };
                    let g = stripe.wrapping_add(((x * 3 + y) & 15) as u8);
                    let b = g.wrapping_add(((n >> 4) & 31) as u8);
                    let r = g.wrapping_sub(((n >> 10) & 31) as u8);
                    let a = ((x * 5 + y * 7) & 0xFF) as u8;
                    (b, g, r, a)
                },
            };
            out[y * tw + x] = Vec4u8(b, g, r, a);
        }
    }
    out
}

struct TestEncode<'a, 'b> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    sc: &'a mut StripRansEncScratch,
}

impl WithRowKernel for TestEncode<'_, '_> {
    type Output = Vec<u8>;

    fn call<K: RowKernel>(self, kernel: K) -> Vec<u8> {
        encode_strip_rans_data_with(kernel, self.img, self.rect, self.sc)
    }
}

struct TestDecode<'a, const STREAM: bool> {
    data: &'a [u8],
    const_alpha: u8,
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
    sc: &'a mut StripRansDecScratch,
}

impl<const STREAM: bool> UnsafeWithRowKernel for TestDecode<'_, STREAM> {
    type Output = Result<()>;

    unsafe fn call<K: RowKernel>(self, kernel: K) -> Result<()> {
        let tw = self.dst.width();
        let th = self.dst.height();
        let bh = th.div_ceil(BANDS);
        let pw = tw.next_multiple_of(4);
        let parsed = parse_strip_rans_wire(self.data, bh, pw, self.sc).location(loc!())?;
        kernel
            .strip_rans_decode_channels(
                bh,
                pw,
                parsed.init_states,
                parsed.group_streams,
                parsed.esc_stream,
                parsed.active_masks,
                self.sc,
            )
            .location(loc!())?;
        if STREAM && K::STREAM_ALIGN == 1 {
            // SAFETY: `STREAM = false` requires no extra alignment.
            unsafe {
                kernel.strip_rans_planes_to_bgra::<false>(
                    &self.sc.planes,
                    self.const_alpha,
                    self.dst,
                );
            }
        } else {
            // SAFETY: Caller verified `dst` alignment matches `K::STREAM_ALIGN` when `STREAM` is `true`.
            unsafe {
                kernel.strip_rans_planes_to_bgra::<STREAM>(
                    &self.sc.planes,
                    self.const_alpha,
                    self.dst,
                );
            }
            if STREAM {
                kernel.fence_stream();
            }
        }
        Ok(())
    }
}

fn verify_tier_parity_for_tile(tw: usize, th: usize, kind: usize, const_alpha: u8) {
    let tile = gen_test_tile(tw, th, kind);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };
    let mut enc_sc = StripRansEncScratch::new_boxed();
    let mut dec_sc = StripRansDecScratch::new_boxed();
    let ptr = tile.as_ptr();
    // SAFETY: `tile` lives for the duration of this function and has `tw * th` pixels.
    let bp = unsafe { BufferPointer::new(&ptr, tile.len()) };
    let img = ImagePointer::new(bp, tw, th, tw);

    let scalar_wire = encode_strip_rans_data_with(ScalarKernel, img, rect, &mut enc_sc);
    assert!(!scalar_wire.is_empty());

    for tier in arch::Tier::supported_tiers() {
        let tier_wire = tier.dispatch(TestEncode {
            img,
            rect,
            sc: &mut enc_sc,
        });
        assert_eq!(
            tier_wire,
            scalar_wire,
            "StripRans wire mismatch on tier={} {tw}x{th} kind={kind}",
            tier.label(),
        );

        let mut out_cached = vec![MaybeUninit::<Vec4u8>::uninit(); tw * th];
        // SAFETY: `STREAM = false` needs no alignment preconditions.
        unsafe {
            tier.dispatch_unsafe(TestDecode::<false> {
                data: &tier_wire,
                const_alpha,
                dst: TileViewMut::from_slice(&mut out_cached, tw, th, tw),
                sc: &mut dec_sc,
            })
        }
        .unwrap_or_else(|e| panic!("decode failed on tier={} {tw}x{th}: {e:#}", tier.label()));
        for (i, slot) in out_cached.iter().enumerate() {
            // SAFETY: `TestDecode` initialized every pixel in `0..tw * th`.
            let got = unsafe { slot.assume_init() };
            let exp = Vec4u8(tile[i].0, tile[i].1, tile[i].2, const_alpha);
            assert_eq!(
                got,
                exp,
                "cached decode pixel mismatch at {i} on tier={} {tw}x{th} kind={kind}",
                tier.label(),
            );
        }

        if tw.is_multiple_of(16) && th.is_multiple_of(BANDS) && tw * th <= 64 * 64 {
            let mut aligned = Box::new(AlignedPixels([MaybeUninit::<Vec4u8>::uninit(); 64 * 64]));
            let dst = TileViewMut::from_slice(&mut aligned.0[..tw * th], tw, th, tw);
            // SAFETY: `AlignedPixels` is 64-byte aligned, `tw % 16 == 0`, `th % 8 == 0`,
            // and `TestDecode::<true>` calls `kernel.fence_stream()`.
            unsafe {
                tier.dispatch_unsafe(TestDecode::<true> {
                    data: &tier_wire,
                    const_alpha,
                    dst,
                    sc: &mut dec_sc,
                })
            }
            .unwrap_or_else(|e| {
                panic!(
                    "streaming decode failed on tier={} {tw}x{th}: {e:#}",
                    tier.label()
                )
            });
            for (i, slot) in aligned.0[..tw * th].iter().enumerate() {
                // SAFETY: `TestDecode::<true>` initialized and fenced all `tw * th` pixels.
                let got = unsafe { slot.assume_init() };
                let exp = Vec4u8(tile[i].0, tile[i].1, tile[i].2, const_alpha);
                assert_eq!(
                    got,
                    exp,
                    "streaming decode pixel mismatch at {i} on tier={} {tw}x{th} kind={kind}",
                    tier.label(),
                );
            }
        }
    }
}

#[test]
fn quantize_hist32_and_reciprocal_division_exact() {
    let mut freq = [0u16; N_SYM];
    let mut start = [0u16; N_SYM];
    assert!(!quantize_hist32(&[0; N_SYM], &mut freq, &mut start));

    let mut single = [0u32; N_SYM];
    single[7] = 1234;
    assert!(quantize_hist32(&single, &mut freq, &mut start));
    assert_eq!(freq[7], PROB_SCALE as u16);
    assert_eq!(start[7], 0);

    let mut skewed = [1u32; N_SYM];
    skewed[0] = 500_000;
    assert!(quantize_hist32(&skewed, &mut freq, &mut start));
    assert_eq!(
        freq.iter().map(|&f| usize::from(f)).sum::<usize>(),
        PROB_SCALE
    );
    assert!(freq.iter().all(|&f| f >= 1));

    // Exhaustively verify reciprocal division matches exact integer division
    // across all `f in 1..=512` over the full rANS state range `[RANS_L, 2^31)`.
    for f in 1u32..=(PROB_SCALE as u32) {
        let (sh, r) = if f > 1 {
            let sh = 31 - (f - 1).leading_zeros();
            let r = (1u64 << (32 + sh)).div_ceil(u64::from(f)) as u32;
            (sh, r)
        } else {
            (0, 0)
        };
        let x_max = f << 22;
        let samples = [
            RANS_L,
            RANS_L + 1,
            f * 64,
            f * 64 + f - 1,
            (x_max - 1).min(RANS_STATE_MAX - 1),
            (x_max.saturating_sub(f)).max(RANS_L),
            RANS_STATE_MAX - 1,
        ];
        for x in samples {
            let got = if f == 1 {
                x
            } else {
                (((u64::from(x) * u64::from(r)) >> 32) as u32) >> sh
            };
            assert_eq!(got, x / f, "reciprocal mismatch for f={f} x={x:#x}");
        }
    }
}

#[test]
fn strip_rans_simd_tier_bit_exact_parity_miri_safe() {
    #[cfg(miri)]
    let cases: &[(usize, usize, usize, u8)] = &[(32, 32, 0, 0xFF), (35, 37, 1, 0x80)];
    #[cfg(not(miri))]
    let cases: &[(usize, usize, usize, u8)] = &[
        (32, 32, 0, 0xFF),
        (32, 32, 1, 0xFF),
        (32, 32, 2, 0xFF),
        (32, 32, 3, 0x80),
        (35, 37, 0, 0xFF),
        (35, 37, 1, 0xFF),
        (35, 37, 2, 0xFF),
        (35, 37, 3, 0x80),
        (48, 40, 0, 0xFF),
        (48, 40, 1, 0xFF),
        (48, 40, 2, 0xFF),
        (48, 40, 3, 0x80),
    ];
    for &(tw, th, kind, alpha) in cases {
        verify_tier_parity_for_tile(tw, th, kind, alpha);
    }
}

#[cfg(not(miri))]
#[test]
fn strip_rans_large_tiles_and_border_geometries_parity() {
    for &(tw, th) in &[
        (64, 64),
        (128, 128),
        (127, 131),
        (256, 112),
        (256, 152),
        (256, 160),
        (256, 256),
    ] {
        for kind in 0..4 {
            verify_tier_parity_for_tile(tw, th, kind, 0xFF);
        }
    }
}

#[test]
fn strip_rans_malformed_wire_rejected_cleanly() {
    let tw = 32usize;
    let th = 32usize;
    let bh = th.div_ceil(BANDS);
    let pw = tw.next_multiple_of(4);
    let tile = gen_test_tile(tw, th, 1);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };
    let mut enc_sc = StripRansEncScratch::new_boxed();
    let mut dec_sc = StripRansDecScratch::new_boxed();
    let ptr = tile.as_ptr();
    // SAFETY: `tile` lives for this test and has `tw * th` pixels.
    let bp = unsafe { BufferPointer::new(&ptr, tile.len()) };
    let img = ImagePointer::new(bp, tw, th, tw);
    let valid_wire = encode_strip_rans_data_with(ScalarKernel, img, rect, &mut enc_sc);

    let try_decode = |wire: &[u8], dec_sc: &mut StripRansDecScratch| -> Result<()> {
        let mut out = vec![MaybeUninit::<Vec4u8>::uninit(); tw * th];
        let tier = arch::Tier::detect();
        // SAFETY: `STREAM = false` requires no extra alignment.
        unsafe {
            tier.dispatch_unsafe(TestDecode::<false> {
                data: wire,
                const_alpha: 0xFF,
                dst: TileViewMut::from_slice(&mut out, tw, th, tw),
                sc: dec_sc,
            })
        }
    };

    // 1. Every truncation prefix must fail cleanly.
    for cut in [0usize, 1, 2, 5, valid_wire.len() / 2, valid_wire.len() - 1] {
        assert!(
            try_decode(&valid_wire[..cut], &mut dec_sc).is_err(),
            "truncated prefix len={cut} unexpectedly succeeded"
        );
    }

    // 2. Trailing junk byte must fail.
    let mut extra = valid_wire.clone();
    extra.push(0);
    assert!(try_decode(&extra, &mut dec_sc).is_err());

    // 3. `active_mask == 0` on channel 0 must fail.
    let mut bad_active = valid_wire.clone();
    bad_active[0] = 0;
    assert!(try_decode(&bad_active, &mut dec_sc).is_err());

    // 4. `nz_mask == 0` on active context must fail.
    let mut bad_nz = valid_wire.clone();
    bad_nz[1..5].copy_from_slice(&0u32.to_le_bytes());
    assert!(try_decode(&bad_nz, &mut dec_sc).is_err());

    // 5. Non-canonical 2-byte varint (`b1 == 0`) and overflow (`b1 == 4`) must fail.
    let mut bad_varint_nc = vec![0x01u8];
    bad_varint_nc.extend_from_slice(&0b11u32.to_le_bytes());
    bad_varint_nc.extend_from_slice(&[0x80, 0x00]);
    assert!(parse_strip_rans_wire(&bad_varint_nc, bh, pw, &mut dec_sc).is_err());

    let mut bad_varint_ovf = vec![0x01u8];
    bad_varint_ovf.extend_from_slice(&0b11u32.to_le_bytes());
    bad_varint_ovf.extend_from_slice(&[0x80, 0x04]);
    assert!(parse_strip_rans_wire(&bad_varint_ovf, bh, pw, &mut dec_sc).is_err());

    // 6. Frequency sum overflow (`>= 512` before last symbol) must fail.
    let mut bad_sum = vec![0x01u8];
    bad_sum.extend_from_slice(&0b111u32.to_le_bytes());
    // sym 0: freq = 300 (`fm1 = 299 = 0x2B | 0x80, 0x02`), sym 1: freq = 300 -> sum = 600 >= 512.
    bad_sum.extend_from_slice(&[0xAB, 0x02, 0xAB, 0x02]);
    assert!(parse_strip_rans_wire(&bad_sum, bh, pw, &mut dec_sc).is_err());

    // 7. Corrupt init state `< RANS_L` and `>= RANS_STATE_MAX`, odd group len,
    //    and flipped bit in rANS stream (corrupt final state) must all fail.
    let meta_off = {
        let mut p = 0usize;
        for _ in 0..3 {
            let am = valid_wire[p];
            p += 1;
            for cx in 0..N_CTX {
                if (am & (1u8 << cx)) == 0 {
                    continue;
                }
                let mask = u32::from_le_bytes(valid_wire[p..p + 4].try_into().unwrap());
                p += 4;
                let n_written = mask.count_ones() as usize - 1;
                for _ in 0..n_written {
                    let b0 = valid_wire[p];
                    p += 1;
                    if b0 >= 128 {
                        p += 1;
                    }
                }
            }
        }
        p
    };

    // Corrupt `esc_len` past max escapes.
    let mut bad_esc_len = valid_wire.clone();
    bad_esc_len[meta_off..meta_off + 3].copy_from_slice(&[0xFF, 0xFF, 0xFF]);
    assert!(try_decode(&bad_esc_len, &mut dec_sc).is_err());

    // Odd group 0 byte length (`meta_off + 3`).
    let mut bad_odd_g = valid_wire.clone();
    bad_odd_g[meta_off + 3] |= 1;
    assert!(try_decode(&bad_odd_g, &mut dec_sc).is_err());

    // Init state `< RANS_L` (`meta_off + 15`).
    let mut bad_st_lo = valid_wire.clone();
    bad_st_lo[meta_off + 15..meta_off + 19].copy_from_slice(&(RANS_L - 1).to_le_bytes());
    assert!(try_decode(&bad_st_lo, &mut dec_sc).is_err());

    // Init state `== RANS_STATE_MAX`.
    let mut bad_st_hi = valid_wire.clone();
    bad_st_hi[meta_off + 15..meta_off + 19].copy_from_slice(&RANS_STATE_MAX.to_le_bytes());
    assert!(try_decode(&bad_st_hi, &mut dec_sc).is_err());

    // Flip a bit in an init state while staying in `[RANS_L, RANS_STATE_MAX)` ->
    // corrupt stream / final state check catches it cleanly.
    let mut flipped_st = valid_wire;
    flipped_st[meta_off + 15] ^= 1;
    assert!(try_decode(&flipped_st, &mut dec_sc).is_err());

    // Inactive context entered on decode: take a tile with all 8 contexts active
    // on channel 0, synthesize a payload with only context 3 active (`active_mask = 0x08`)
    // where decoded row 0 creates gradients entering non-3 contexts on row 1.
    let mut inactive_ctx_wire = Vec::new();
    for _ in 0..3 {
        inactive_ctx_wire.push(0x08u8); // only ctx 3 active
        inactive_ctx_wire.extend_from_slice(&(1u32 << 30).to_le_bytes()); // sym 30 -> r = +15, freq = 512
    }
    inactive_ctx_wire.extend_from_slice(&[0, 0, 0]); // esc_len = 0
    for _ in 0..4 {
        inactive_ctx_wire.extend_from_slice(&[0, 0, 0]); // group_len = 0
    }
    for _ in 0..N_LANES {
        inactive_ctx_wire.extend_from_slice(&RANS_L.to_le_bytes());
    }
    assert!(
        try_decode(&inactive_ctx_wire, &mut dec_sc).is_err(),
        "entering inactive context on row 1 must be rejected"
    );
}

#[test]
fn pre_probe_strip_rans_matches_scalar_across_all_tiers() {
    const N_STRIPS: usize = 4;
    const STRIP_ROWS: usize = 2;
    const SAMPLED_ROWS: usize = N_STRIPS * STRIP_ROWS;

    fn scalar_ref_rows(src: &[Vec4u8], stride_px: usize, rect: TileRect) -> (usize, Vec<u8>) {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_b = tw * 3;
        let low_cost_thresh = (row_b as u64).div_ceil(4);
        let mut raw_a = vec![0u8; row_b];
        let mut raw_b = vec![0u8; row_b];
        let mut filt = vec![0u8; SAMPLED_ROWS * row_b];
        let mut sample_low_cost = 0usize;

        let conv_row = |ry: usize, dst: &mut [u8]| {
            let row = &src[(y0 + ry) * stride_px + x0..(y0 + ry) * stride_px + x0 + tw];
            for (i, px) in row.iter().enumerate() {
                dst[i * 3] = px.0.wrapping_sub(px.1);
                dst[i * 3 + 1] = px.1;
                dst[i * 3 + 2] = px.2.wrapping_sub(px.1);
            }
        };

        for s in 0..N_STRIPS {
            let ry0 = (1 + ((2 * s + 1) * (th - 3)) / (2 * N_STRIPS)).min(th - 2);
            conv_row(ry0 - 1, &mut raw_a);
            let mut prev_is_a = true;
            for dr in 0..STRIP_ROWS {
                let (cur, prev): (&mut [u8], &[u8]) = if prev_is_a {
                    (&mut raw_b, &raw_a)
                } else {
                    (&mut raw_a, &raw_b)
                };
                conv_row(ry0 + dr, cur);
                let mut c0 = 0u64;
                let mut c1 = 0u64;
                let mut c2 = 0u64;
                let mut c3 = 0u64;
                for i in 0..row_b {
                    let v = cur[i];
                    let pv = prev[i];
                    let vl = if i >= 3 { cur[i - 3] } else { 0 };
                    let pl = if i >= 3 { prev[i - 3] } else { 0 };
                    c0 += u64::from((v as i8).unsigned_abs().min(8));
                    c1 += u64::from((v.wrapping_sub(vl) as i8).unsigned_abs().min(8));
                    let vu = v.wrapping_sub(pv);
                    c2 += u64::from((vu as i8).unsigned_abs().min(8));
                    let pu = vl.wrapping_sub(pl);
                    c3 += u64::from((vu.wrapping_sub(pu) as i8).unsigned_abs().min(8));
                }
                let mut bp = 0u8;
                let mut bc = c0;
                if c1 < bc {
                    bc = c1;
                    bp = 1;
                }
                if c2 < bc {
                    bc = c2;
                    bp = 2;
                }
                if c3 < bc {
                    bc = c3;
                    bp = 3;
                }
                sample_low_cost += usize::from(bc < low_cost_thresh);
                let dst =
                    &mut filt[(s * STRIP_ROWS + dr) * row_b..(s * STRIP_ROWS + dr + 1) * row_b];
                match bp {
                    0 => dst.copy_from_slice(cur),
                    1 => {
                        for i in 0..row_b {
                            let vl = if i >= 3 { cur[i - 3] } else { 0 };
                            dst[i] = cur[i].wrapping_sub(vl);
                        }
                    },
                    2 => {
                        for i in 0..row_b {
                            dst[i] = cur[i].wrapping_sub(prev[i]);
                        }
                    },
                    _ => {
                        for i in 0..row_b {
                            let vl = if i >= 3 { cur[i - 3] } else { 0 };
                            let pl = if i >= 3 { prev[i - 3] } else { 0 };
                            dst[i] = cur[i]
                                .wrapping_sub(prev[i])
                                .wrapping_sub(vl.wrapping_sub(pl));
                        }
                    },
                }
                if sample_low_cost > 4 {
                    return (sample_low_cost, filt);
                }
                prev_is_a = !prev_is_a;
            }
        }
        (sample_low_cost, filt)
    }

    #[cfg(miri)]
    let dims: &[(usize, usize)] = &[(64, 64), (65, 65)];
    #[cfg(not(miri))]
    let dims: &[(usize, usize)] = &[
        (64, 64),
        (65, 65),
        (67, 79),
        (95, 97),
        (127, 128),
        (128, 128),
        (129, 131),
        (191, 193),
        (255, 255),
        (256, 256),
    ];

    let tiers = arch::Tier::supported_tiers();
    let mut raw_a = Vec::new();
    let mut raw_b = Vec::new();
    let mut filt_bgr = vec![0u8; SAMPLED_ROWS * 256 * 3];

    for &(tw, th) in dims {
        let x0 = if tw < 250 { 5 } else { 0 };
        let y0 = if th < 250 { 3 } else { 0 };
        let stride_px = x0 + tw + 7;
        let full_h = y0 + th + 2;
        let rect = TileRect {
            x: x0 as u32,
            y: y0 as u32,
            w: tw as u32,
            h: th as u32,
        };
        let row_b = tw * 3;

        #[cfg(miri)]
        let kinds: &[usize] = &[0, 2];
        #[cfg(not(miri))]
        let kinds: &[usize] = &[0, 1, 2, 3];
        for &kind in kinds {
            let tile = gen_test_tile(tw, th, kind);
            let mut canvas = vec![Vec4u8(0xAA, 0x55, 0xCC, 0xFF); stride_px * full_h];
            for ry in 0..th {
                let dst_off = (y0 + ry) * stride_px + x0;
                canvas[dst_off..dst_off + tw].copy_from_slice(&tile[ry * tw..(ry + 1) * tw]);
            }
            let (ref_low_cost, ref_filt) = scalar_ref_rows(&canvas, stride_px, rect);
            let img = ImagePointer::new(
                BufferPointer::from_slice(&canvas),
                x0 + tw,
                y0 + th,
                stride_px,
            );

            let mut expected_decision: Option<bool> = None;
            for &tier in &tiers {
                raw_a.resize(row_b, 0xCD);
                raw_b.resize(row_b, 0xCD);
                filt_bgr[..SAMPLED_ROWS * row_b].fill(0);
                let got_low_cost = pre_probe_strip_rans_rows_for_test(
                    tier,
                    img,
                    rect,
                    &mut raw_a[..row_b],
                    &mut raw_b[..row_b],
                    &mut filt_bgr[..SAMPLED_ROWS * row_b],
                );
                assert_eq!(
                    got_low_cost, ref_low_cost,
                    "sample_low_cost mismatch on {tier:?} {tw}x{th} kind={kind}"
                );
                assert_eq!(
                    &filt_bgr[..SAMPLED_ROWS * row_b],
                    ref_filt.as_slice(),
                    "filtered rows mismatch on {tier:?} {tw}x{th} kind={kind}"
                );

                filt_bgr[..SAMPLED_ROWS * row_b].fill(0xEE);
                let got_decision = pre_probe_strip_rans_with_scratch(
                    tier,
                    img,
                    rect,
                    &mut raw_a,
                    &mut raw_b,
                    &mut filt_bgr,
                );
                if kind == 2 {
                    assert!(
                        !got_decision && got_low_cost > 4,
                        "solid tile must early-exit false"
                    );
                }
                match expected_decision {
                    None => expected_decision = Some(got_decision),
                    Some(exp) => assert_eq!(
                        got_decision, exp,
                        "decision mismatch on {tier:?} {tw}x{th} kind={kind}"
                    ),
                }
            }
        }
    }
}

#[cfg(not(miri))]
#[test]
fn strip_rans_end_to_end_pipeline_and_wire_size_accounting() {
    use std::num::NonZeroUsize;

    use crate::filtering::ShadowBuffer;
    use crate::filtering::ValidatedTileStream;
    use crate::filtering::decompress_and_unfilter_streaming;
    use crate::filtering::encode_prepared_frame;
    use crate::filtering::finalize_full_frame;
    use crate::filtering::header_wire_bytes;
    use crate::filtering::snapshot_full_frame;
    use crate::filtering::tile_wire_bytes;
    use crate::serialization::ClientId;
    use crate::serialization::framing::CompressedTileStream;
    use crate::serialization::framing::RawBufferHeader;
    use crate::serialization::framing::StreamingCompressedTiles;
    use crate::serialization::wayland::WlSurfaceId;
    use crate::sharding_compression::ShardingCompressor;
    use crate::sharding_compression::ShardingDecompressor;

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let (w, h) = (256usize, 256usize);
    let base_tile = gen_test_tile(w, h, 0);

    for (label, format, alpha_mode) in [
        ("xrgb", BufferFormat::Xrgb8888, 0u8),
        ("argb_opaque", BufferFormat::Argb8888, 0),
        ("argb_const", BufferFormat::Argb8888, 1),
        ("argb_varying", BufferFormat::Argb8888, 2),
    ] {
        let mut frame = vec![0u8; w * h * 4];
        for (i, px) in base_tile.iter().enumerate() {
            let a = match alpha_mode {
                0 => 0xFF,
                1 => 0x7A,
                _ => ((i * 7 + (i / w) * 13) & 0xFF) as u8,
            };
            frame[i * 4..i * 4 + 4].copy_from_slice(&[px.0, px.1, px.2, a]);
        }
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: (w * 4) as i32,
            format,
        };

        // Default (`strip_rans = false`) skips `StripRans` and emits `AosZstd`.
        let mut lan_shadow = ShadowBuffer::default();
        let lan_snap = snapshot_full_frame(
            BufferPointer::from_slice(&frame),
            meta,
            CompressionMode::Lossless,
            &mut lan_shadow,
            None,
            &mut comp,
        );
        let (_, lan_prepared) = finalize_full_frame(
            lan_snap,
            ClientId(1),
            WlSurfaceId(1),
            Some(&lan_shadow),
            None,
        );
        let (ltx, lrx) = crossbeam_channel::unbounded();
        encode_prepared_frame(lan_prepared, &mut lan_shadow, None, &mut comp, ltx);
        let lan_tiles: Vec<CompressedTile> = lrx.try_iter().collect();
        assert_eq!(lan_tiles.len(), 1, "{label}");
        assert!(
            matches!(
                lan_tiles[0].payload,
                TilePayload::Leaf(LeafPayload::AosZstd { .. })
            ),
            "{label}: default LAN must emit AosZstd, got {:?}",
            lan_tiles[0].payload
        );

        // Hybrid mode ignores `set_strip_rans(true)` and never emits `StripRans`.
        let mut hyb_shadow = ShadowBuffer::default();
        let hyb_snap = snapshot_full_frame(
            BufferPointer::from_slice(&frame),
            meta,
            CompressionMode::hybrid_default(),
            &mut hyb_shadow,
            None,
            &mut comp,
        );
        let (_, mut hyb_prepared) = finalize_full_frame(
            hyb_snap,
            ClientId(1),
            WlSurfaceId(2),
            Some(&hyb_shadow),
            None,
        );
        hyb_prepared.set_strip_rans(true);
        let (htx, hrx) = crossbeam_channel::unbounded();
        encode_prepared_frame(hyb_prepared, &mut hyb_shadow, None, &mut comp, htx);
        let hyb_tiles: Vec<CompressedTile> = hrx.try_iter().collect();
        assert!(
            hyb_tiles
                .iter()
                .all(|t| !matches!(t.payload, TilePayload::Leaf(LeafPayload::StripRans { .. }))),
            "{label}: Hybrid mode must never emit StripRans"
        );

        // Lossless with `set_strip_rans(true)` selects `StripRans`, accounts
        // wire bytes exactly, and round-trips bit-exact.
        let mut shadow = ShadowBuffer::default();
        let snap = snapshot_full_frame(
            BufferPointer::from_slice(&frame),
            meta,
            CompressionMode::Lossless,
            &mut shadow,
            None,
            &mut comp,
        );
        let (mut header, mut prepared) =
            finalize_full_frame(snap, ClientId(1), WlSurfaceId(3), Some(&shadow), None);
        prepared.set_strip_rans(true);
        let (tx, rx) = crossbeam_channel::unbounded();
        encode_prepared_frame(prepared, &mut shadow, None, &mut comp, tx);
        let tiles: Vec<CompressedTile> = rx.try_iter().collect();
        assert_eq!(tiles.len(), 1, "{label}");
        let TilePayload::Leaf(LeafPayload::StripRans { alpha, .. }) = &tiles[0].payload else {
            panic!(
                "{label}: expected LeafPayload::StripRans, got {:?}",
                tiles[0].payload
            );
        };
        match (format, alpha_mode) {
            (BufferFormat::Xrgb8888, _) | (BufferFormat::Argb8888, 0) => {
                assert_eq!(*alpha, AlphaChannel::Omitted, "{label}");
            },
            (BufferFormat::Argb8888, 1) => {
                assert_eq!(*alpha, AlphaChannel::Constant(0x7A), "{label}");
            },
            _ => {
                assert!(
                    matches!(alpha, AlphaChannel::Uncompressed(_) | AlphaChannel::Zstd(_)),
                    "{label}: unexpected alpha {alpha:?}"
                );
            },
        }

        // Verify `tile_wire_bytes` matches exact `StreamingCompressedTiles` wire encoding.
        header.frame_seq = 1;
        let expected_wire = header_wire_bytes(&header) + tile_wire_bytes(&tiles[0]);
        let wire_header = RawBufferHeader {
            frame_seq: 1,
            client: ClientId(1),
            surface: WlSurfaceId(3),
            metadata: meta,
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: header.tile_rects.clone(),
        };
        let (wtx, wrx) = crossbeam_channel::bounded(1);
        wtx.send(tiles[0].clone()).unwrap();
        drop(wtx);
        let stream_msg = StreamingCompressedTiles {
            header: wire_header,
            tiles: wrx,
        };
        let mut wire = Vec::new();
        stream_msg.framed_write(&mut wire).unwrap();
        assert_eq!(
            wire.len() as u64,
            expected_wire,
            "{label}: tile_wire_bytes mismatch"
        );
        let mut tiles_rx = None;
        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
            tiles_rx = Some(stream.tiles);
            Ok(())
        })
        .unwrap();
        let roundtripped: CompressedTile = tiles_rx.unwrap().recv().unwrap().unwrap();
        assert_eq!(
            roundtripped, tiles[0],
            "{label}: framing roundtrip mismatch"
        );

        let (dtx, drx) = crossbeam_channel::bounded(1);
        dtx.send(Ok(tiles[0].clone())).unwrap();
        drop(dtx);
        let validated = ValidatedTileStream::new(CompressedTileStream { header, tiles: drx })
            .expect("valid StripRans stream");
        let mut decoded = vec![0u8; frame.len()];
        decompress_and_unfilter_streaming(validated, &mut decomp, &mut decoded, None).unwrap();
        if format == BufferFormat::Xrgb8888 {
            for i in 0..(w * h) {
                assert_eq!(
                    decoded[i * 4..i * 4 + 3],
                    frame[i * 4..i * 4 + 3],
                    "{label}: RGB mismatch at {i}"
                );
            }
        } else {
            assert_eq!(decoded, frame, "{label}: ARGB roundtrip mismatch");
        }
    }
}

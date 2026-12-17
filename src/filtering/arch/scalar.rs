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

//! Portable scalar reference [`RowKernel`] implementation and fallback `Tier`.
//!
//! [`ScalarKernel`] is used as the baseline SSE2-only `x86_64` tier, the
//! non-`x86_64`/non-`aarch64` fallback backend, and the bit-exact test
//! reference for all SIMD kernels.

use std::mem::MaybeUninit;
use std::ptr;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::BandRepRowKernel;
use crate::filtering::PaletteKernel;
use crate::filtering::RowDiffKernel;
#[cfg(doc)]
use crate::filtering::RowKernel;
use crate::filtering::StripRansKernel;
use crate::filtering::band_reprow::SelS8RowCounts;
use crate::filtering::band_reprow::build_side_rep_words_scalar;
use crate::filtering::band_reprow::decode_sc_band_tail_scalar;
use crate::filtering::band_reprow::encode_sc_band_tail_scalar;
use crate::filtering::band_reprow::row_first_diff_x_rgb_scalar;
use crate::filtering::band_reprow::row_last_diff_end_rgb_scalar;
use crate::filtering::band_reprow::rows_eq_rgb_scalar;
use crate::filtering::band_reprow::scan_sel_s8_row_pair_scalar;
use crate::filtering::capped_sad_byte;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_1bpp_scalar;
use crate::filtering::palette::decode_palette_2bpp_scalar;
use crate::filtering::palette::decode_palette_4bpp_scalar;
use crate::filtering::palette::decode_palette_8bpp_scalar;
use crate::filtering::palette::has_chroma_bleed_2x2_row_pair_scalar;
use crate::filtering::palette::pack_palette_indices_scalar;
use crate::filtering::palette::scan_bimodal_row_scalar;
use crate::filtering::palette::scan_guillotine_strip_row_scalar;
use crate::filtering::palette::validate_palette_indices_scalar;
use crate::filtering::scroll;
use crate::filtering::strip_rans::MAX_PLANE_BYTES;
use crate::filtering::strip_rans::N_GROUPS;
use crate::filtering::strip_rans::N_LANES;
use crate::filtering::strip_rans::StripRansDecScratch;
use crate::filtering::strip_rans::StripRansEncScratch;
use crate::filtering::strip_rans::bgra_to_planes_scalar;
use crate::filtering::strip_rans::decode_channels_scalar;
use crate::filtering::strip_rans::encode_32way_scalar;
use crate::filtering::strip_rans::forward_med_and_ctx_scalar;
use crate::filtering::strip_rans::planes_to_bgra_scalar;
use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::prelude::*;
use crate::serialization::framing::TILE_H;
use crate::vec4u8::Vec4u8;

#[cfg_attr(
    not(any(
        test,
        all(
            target_arch = "x86_64",
            not(target_feature = "ssse3"),
            not(target_feature = "avx2"),
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ),
        not(any(
            target_arch = "x86_64",
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ),
        )),
    )),
    allow(dead_code)
)]
#[inline(always)]
fn hash_strip_words_scalar(p: &[u32; scroll::STRIP_W]) -> u64 {
    let m = &scroll::STRIP_HASH_MULS;
    let mut t = [0u64; 4];
    for (l, slot) in t.iter_mut().enumerate() {
        let a0 = u64::from(p[2 * l]).wrapping_mul(u64::from(m[2 * l]));
        let a1 = u64::from(p[2 * l + 1]).wrapping_mul(u64::from(m[2 * l + 1]));
        let b0 = u64::from(p[8 + 2 * l]).wrapping_mul(u64::from(m[8 + 2 * l]));
        let b1 = u64::from(p[8 + 2 * l + 1]).wrapping_mul(u64::from(m[8 + 2 * l + 1]));
        *slot = (a0 ^ b0).wrapping_add(a1 ^ b1);
    }
    scroll::finalize_strip_hash(t[0] ^ t[2], t[1] ^ t[3])
}

#[cfg_attr(
    not(any(
        test,
        all(
            target_arch = "x86_64",
            not(target_feature = "ssse3"),
            not(target_feature = "avx2"),
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ),
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
    )),
    allow(dead_code)
)]
#[derive(Copy, Clone)]
pub(crate) struct ScalarKernel;

impl RowDiffKernel for ScalarKernel {
    const STREAM_ALIGN: usize = 1;

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        dst.fill(MaybeUninit::new(pixel));
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        dst.write_copy_of_slice(src);
    }

    #[inline(always)]
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: Caller guarantees non-overlapping readable `src` and writable `dst`.
        unsafe { ptr::copy_nonoverlapping(src, dst, len) };
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        let n = src.len();
        assert_eq!(shadow.len(), n);
        let shadow = &mut shadow[..n];
        let mut first = usize::MAX;
        let mut last_end = 0usize;
        for (j, (s, dst)) in (&src).into_iter().zip(shadow.iter_mut()).enumerate() {
            let d = *dst;
            let differs = if HAS_ALPHA {
                s != d
            } else {
                s.0 != d.0 || s.1 != d.1 || s.2 != d.2
            };
            if differs {
                *dst = s;
                if first == usize::MAX {
                    first = j;
                }
                last_end = j + 1;
            }
        }
        (first != usize::MAX).then_some((first, last_end))
    }

    #[inline(always)]
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        let n = src.len();
        assert_eq!(prev_shadow.len(), n);
        assert_eq!(dst_shadow.len(), n);
        let mut first = usize::MAX;
        let mut last_end = 0usize;
        for (j, ((s, &d), dst)) in (&src)
            .into_iter()
            .zip(prev_shadow.iter())
            .zip(dst_shadow.iter_mut())
            .enumerate()
        {
            let differs = if HAS_ALPHA {
                s != d
            } else {
                s.0 != d.0 || s.1 != d.1 || s.2 != d.2
            };
            if differs {
                *dst = s;
                if first == usize::MAX {
                    first = j;
                }
                last_end = j + 1;
            } else {
                *dst = d;
            }
        }
        (first != usize::MAX).then_some((first, last_end))
    }

    #[inline(always)]
    unsafe fn copy_and_scan_row<const HAS_ALPHA: bool>(
        self,
        src: *const u8,
        dst: *mut u8,
        n_px: usize,
        first_word: u32,
    ) -> (bool, bool) {
        let mut diff = 0u32;
        let mut alpha_and = u32::MAX;
        for j in 0..n_px {
            let off = j * 4;
            // SAFETY: Caller guarantees `src` readable and `dst` writable for
            // `n_px * 4` bytes and non-overlapping.
            let raw = unsafe {
                let w = src.add(off).cast::<u32>().read_unaligned();
                dst.add(off).cast::<u32>().write_unaligned(w);
                w
            };
            let canon = if HAS_ALPHA {
                raw
            } else {
                raw | XRGB_ALPHA_MASK_U32
            };
            diff |= canon ^ first_word;
            if HAS_ALPHA {
                alpha_and &= canon;
            }
        }
        (
            diff == 0,
            !HAS_ALPHA || (alpha_and & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32,
        )
    }

    #[inline(always)]
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool> {
        let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
        let mut c_words = [0u32; scroll::STRIP_W];
        let mut changed_diff = 0u32;
        for (i, slot) in c_words.iter_mut().enumerate() {
            // SAFETY: Caller guarantees `curr` and `prev` are readable for 16 pixels.
            let (cpx, ppx) = unsafe { (curr.add(i).read(), prev.add(i).read()) };
            let cw = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
            let pw = u32::from_le_bytes([ppx.0, ppx.1, ppx.2, ppx.3]) & mask;
            *slot = cw;
            changed_diff |= cw ^ pw;
        }
        if changed_diff == 0 {
            return None;
        }
        let c0 = c_words[0];
        let mut uniform_diff = 0u32;
        for &cw in &c_words[1..] {
            uniform_diff |= cw ^ c0;
        }
        Some(uniform_diff != 0)
    }

    #[inline(always)]
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>) {
        let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
        let mut c_words = [0u32; scroll::STRIP_W];
        let mut changed_diff = 0u32;
        for (i, slot) in c_words.iter_mut().enumerate() {
            // SAFETY: Caller guarantees `curr` and `prev` are readable for 16 pixels.
            let (cpx, ppx) = unsafe { (curr.add(i).read(), prev.add(i).read()) };
            let cw = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
            let pw = u32::from_le_bytes([ppx.0, ppx.1, ppx.2, ppx.3]) & mask;
            *slot = cw;
            changed_diff |= cw ^ pw;
        }
        if changed_diff == 0 {
            return (false, None);
        }
        let c0 = c_words[0];
        let mut uniform_diff = 0u32;
        for &cw in &c_words[1..] {
            uniform_diff |= cw ^ c0;
        }
        if uniform_diff == 0 {
            return (true, None);
        }
        (true, Some(hash_strip_words_scalar(&c_words)))
    }

    #[inline(always)]
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64> {
        let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
        let mut p_words = [0u32; scroll::STRIP_W];
        for (i, slot) in p_words.iter_mut().enumerate() {
            // SAFETY: Caller guarantees `prev` is readable for 16 pixels.
            let ppx = unsafe { prev.add(i).read() };
            *slot = u32::from_le_bytes([ppx.0, ppx.1, ppx.2, ppx.3]) & mask;
        }
        let p0 = p_words[0];
        let mut uniform_diff = 0u32;
        for &pw in &p_words[1..] {
            uniform_diff |= pw ^ p0;
        }
        (uniform_diff != 0).then(|| hash_strip_words_scalar(&p_words))
    }

    #[inline(always)]
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32 {
        let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
        let mut ok = 0usize;
        let mut moved = 0usize;
        for i in 0..scroll::STRIP_W {
            // SAFETY: Caller guarantees `curr`, `prev_src`, `prev_dst` are readable for 16 pixels.
            let (cpx, pspx) = unsafe { (curr.add(i).read(), prev_src.add(i).read()) };
            let c = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
            let ps = u32::from_le_bytes([pspx.0, pspx.1, pspx.2, pspx.3]) & mask;
            if c == ps {
                ok += 1;
                // SAFETY: Caller guarantees `prev_dst` is readable for 16 pixels.
                let p0px = unsafe { prev_dst.add(i).read() };
                let p0 = u32::from_le_bytes([p0px.0, p0px.1, p0px.2, p0px.3]) & mask;
                if c != p0 {
                    moved += 1;
                }
            }
        }
        if ok * 4 >= scroll::STRIP_W * 3 {
            if moved > 0 { 3 } else { 0 }
        } else {
            -4
        }
    }

    #[inline(always)]
    fn fence_stream(self) {}
}

impl AosKernel for ScalarKernel {
    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        let tw = src.len();
        assert_eq!(dst_bgr.len(), tw * 3);
        let dst_bgr = &mut dst_bgr.as_chunks_mut::<3>().0[..tw];
        let dst_alpha = if HAS_ALPHA {
            assert_eq!(dst_alpha.len(), tw);
            &mut dst_alpha[..tw]
        } else {
            &mut []
        };
        for (i, px) in (&src).into_iter().enumerate() {
            let bgr = &mut dst_bgr[i];
            bgr[0] = px.0.wrapping_sub(px.1);
            bgr[1] = px.1;
            bgr[2] = px.2.wrapping_sub(px.1);
            if HAS_ALPHA {
                dst_alpha[i] = px.3;
            }
        }
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        let len = cur.len();
        assert_eq!(dst.len(), len);
        let mut s_none = 0u64;
        let mut s_sub = 0u64;
        for j in 0..len {
            let c = cur[j];
            let p = if j >= 3 { cur[j - 3] } else { 0 };
            let sub = c.wrapping_sub(p);
            dst[j] = sub;
            s_none += capped_sad_byte(c);
            s_sub += capped_sad_byte(sub);
        }
        (s_none, s_sub)
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        let len = cur.len();
        assert_eq!(prev.len(), len);
        assert_eq!(dst_up.len(), len);
        let mut s_none = 0u64;
        let mut s_sub = 0u64;
        let mut s_up = 0u64;
        let mut s_su = 0u64;
        for j in 0..len {
            let c = cur[j];
            let up = c.wrapping_sub(prev[j]);
            dst_up[j] = up;
            let (pc, pu) = if j >= 3 {
                (cur[j - 3], cur[j - 3].wrapping_sub(prev[j - 3]))
            } else {
                (0, 0)
            };
            let sub = c.wrapping_sub(pc);
            let su = up.wrapping_sub(pu);
            s_none += capped_sad_byte(c);
            s_sub += capped_sad_byte(sub);
            s_up += capped_sad_byte(up);
            s_su += capped_sad_byte(su);
        }
        [s_none, s_sub, s_up, s_su]
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(dst.len(), len);
        for j in 0..len {
            let p = if j >= 3 { src[j - 3] } else { 0 };
            dst[j] = src[j].wrapping_sub(p);
        }
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        for j in (3..buf.len()).rev() {
            buf[j] = buf[j].wrapping_sub(buf[j - 3]);
        }
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(dst.len(), len);
        for j in 0..len {
            let p = if j >= 3 { dst[j - 3] } else { 0 };
            dst[j] = src[j].wrapping_add(p);
        }
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(prev.len(), len);
        assert_eq!(dst.len(), len);
        for j in 0..len {
            dst[j] = src[j].wrapping_add(prev[j]);
        }
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(prev.len(), len);
        assert_eq!(dst.len(), len);
        assert!(len.is_multiple_of(3));
        let (src_px, _) = src.as_chunks::<3>();
        let (prev_px, _) = prev.as_chunks::<3>();
        let (dst_px, _) = dst.as_chunks_mut::<3>();
        let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
        for ((&[s0, s1, s2], &[p0, p1, p2]), out) in src_px.iter().zip(prev_px).zip(dst_px) {
            a0 = a0.wrapping_add(s0);
            a1 = a1.wrapping_add(s1);
            a2 = a2.wrapping_add(s2);
            *out = [
                a0.wrapping_add(p0),
                a1.wrapping_add(p1),
                a2.wrapping_add(p2),
            ];
        }
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        assert_eq!(src_bgr.len(), tw * 3);
        assert!(CONST_ALPHA || alpha_row.len() == tw);
        let (src_px, _) = src_bgr.as_chunks::<3>();
        if CONST_ALPHA {
            for (out, &[db, g, dr]) in dst.iter_mut().zip(src_px) {
                out.write(Vec4u8(
                    db.wrapping_add(g),
                    g,
                    dr.wrapping_add(g),
                    const_alpha,
                ));
            }
        } else {
            for ((out, &[db, g, dr]), &a) in dst.iter_mut().zip(src_px).zip(alpha_row) {
                out.write(Vec4u8(db.wrapping_add(g), g, dr.wrapping_add(g), a));
            }
        }
    }

    #[inline(always)]
    unsafe fn row_up_subgreen_bgr3_to_bgra<
        const STREAM: bool,
        const CONST_ALPHA: bool,
        const WRITE_DEC: bool,
    >(
        self,
        filt_bgr: &[u8],
        prev_bgr: &[u8],
        cur_dec: &mut [u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        let row_b = tw * 3;
        assert_eq!(filt_bgr.len(), row_b);
        assert_eq!(prev_bgr.len(), row_b);
        assert!(!WRITE_DEC || cur_dec.len() == row_b);
        assert!(CONST_ALPHA || alpha_row.len() == tw);
        let (filt_px, _) = filt_bgr.as_chunks::<3>();
        let (prev_px, _) = prev_bgr.as_chunks::<3>();
        if WRITE_DEC {
            let (dec_px, _) = cur_dec.as_chunks_mut::<3>();
            if CONST_ALPHA {
                for (((out, &[fb, fg, fr]), &[pb, pg, pr]), dec) in
                    dst.iter_mut().zip(filt_px).zip(prev_px).zip(dec_px)
                {
                    let db = fb.wrapping_add(pb);
                    let dg = fg.wrapping_add(pg);
                    let dr = fr.wrapping_add(pr);
                    *dec = [db, dg, dr];
                    out.write(Vec4u8(
                        db.wrapping_add(dg),
                        dg,
                        dr.wrapping_add(dg),
                        const_alpha,
                    ));
                }
            } else {
                for ((((out, &[fb, fg, fr]), &[pb, pg, pr]), dec), &a) in dst
                    .iter_mut()
                    .zip(filt_px)
                    .zip(prev_px)
                    .zip(dec_px)
                    .zip(alpha_row)
                {
                    let db = fb.wrapping_add(pb);
                    let dg = fg.wrapping_add(pg);
                    let dr = fr.wrapping_add(pr);
                    *dec = [db, dg, dr];
                    out.write(Vec4u8(db.wrapping_add(dg), dg, dr.wrapping_add(dg), a));
                }
            }
        } else if CONST_ALPHA {
            for ((out, &[fb, fg, fr]), &[pb, pg, pr]) in dst.iter_mut().zip(filt_px).zip(prev_px) {
                let db = fb.wrapping_add(pb);
                let dg = fg.wrapping_add(pg);
                let dr = fr.wrapping_add(pr);
                out.write(Vec4u8(
                    db.wrapping_add(dg),
                    dg,
                    dr.wrapping_add(dg),
                    const_alpha,
                ));
            }
        } else {
            for (((out, &[fb, fg, fr]), &[pb, pg, pr]), &a) in
                dst.iter_mut().zip(filt_px).zip(prev_px).zip(alpha_row)
            {
                let db = fb.wrapping_add(pb);
                let dg = fg.wrapping_add(pg);
                let dr = fr.wrapping_add(pr);
                out.write(Vec4u8(db.wrapping_add(dg), dg, dr.wrapping_add(dg), a));
            }
        }
    }

    #[inline(always)]
    unsafe fn merge_bgrx_alpha_row<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src: &[Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        assert_eq!(src.len(), tw);
        assert!(CONST_ALPHA || alpha_row.len() == tw);
        if CONST_ALPHA {
            let a_hi = u32::from(const_alpha) << 24;
            for (out, &px) in dst.iter_mut().zip(src) {
                let v = (u32::from_le_bytes([px.0, px.1, px.2, px.3]) & 0x00FF_FFFF) | a_hi;
                out.write(bytemuck::cast(v.to_le_bytes()));
            }
        } else {
            for ((out, &px), &a) in dst.iter_mut().zip(src).zip(alpha_row) {
                let v = (u32::from_le_bytes([px.0, px.1, px.2, px.3]) & 0x00FF_FFFF)
                    | (u32::from(a) << 24);
                out.write(bytemuck::cast(v.to_le_bytes()));
            }
        }
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        assert!(CONST_ALPHA || alpha_row.len() == pixels.len());
        if CONST_ALPHA {
            for px in pixels {
                px.3 = const_alpha;
            }
        } else {
            for (px, &a) in pixels.iter_mut().zip(alpha_row) {
                px.3 = a;
            }
        }
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        let first = *data.first()?;
        let pat = u64::from(first) * 0x0101_0101_0101_0101;
        let (chunks, tail) = data.as_chunks::<8>();
        let mut diff = 0u64;
        for chunk in chunks {
            diff |= u64::from_ne_bytes(*chunk) ^ pat;
        }
        if diff != 0 {
            return None;
        }
        tail.iter().all(|&b| b == first).then_some(first)
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(dst.len(), len);
        let mut prev = 0u8;
        for j in 0..len {
            let cur = src[j];
            dst[j] = cur.wrapping_sub(prev);
            prev = cur;
        }
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = cur.len();
        assert_eq!(prev.len(), len);
        assert_eq!(dst.len(), len);
        for j in 0..len {
            dst[j] = cur[j].wrapping_sub(prev[j]);
        }
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(dst.len(), len);
        let mut acc = 0u8;
        for j in 0..len {
            acc = acc.wrapping_add(src[j]);
            dst[j] = acc;
        }
    }
}

impl PaletteKernel for ScalarKernel {
    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        validate_palette_indices_scalar(n_colors, packed)
    }

    #[inline(always)]
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
        pack_palette_indices_scalar(indices, n_colors, packed)
    }

    #[inline(always)]
    unsafe fn decode_palette_1bpp_row<const STREAM: bool>(
        self,
        c0: Vec4u8,
        c1: Vec4u8,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_1bpp_scalar(c0, c1, packed, idx_pos, dst);
    }

    #[inline(always)]
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_2bpp_scalar(lut, packed, idx_pos, dst);
    }

    #[inline(always)]
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_4bpp_scalar(&lut.colors, packed, idx_pos, dst);
    }

    #[inline(always)]
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_8bpp_scalar(lut, packed_row, dst);
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
        unsafe { scan_bimodal_row_scalar(row_ptr, tw) }
    }

    #[inline(always)]
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool {
        // SAFETY: Caller guarantees `r0` and `r1` are each valid for `tw` reads.
        unsafe { has_chroma_bleed_2x2_row_pair_scalar(r0, r1, tw) }
    }

    #[inline(always)]
    unsafe fn scan_guillotine_strip_row(
        self,
        row_ptr: *const Vec4u8,
        tw: usize,
        shift: u32,
        sx_sm: &mut [u16; 16],
        sx_mid: &mut [u16; 16],
        sx_sh: &mut [u16; 16],
    ) -> (usize, usize, usize, usize) {
        // SAFETY: Caller guarantees `row_ptr` valid for `tw` (`2..=SUBTILE_W`) reads and `shift` in `{3, 4}`.
        unsafe { scan_guillotine_strip_row_scalar(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh) }
    }
}

impl BandRepRowKernel for ScalarKernel {
    #[inline(always)]
    unsafe fn scan_sel_s8_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> SelS8RowCounts {
        // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw >= 2` reads.
        unsafe { scan_sel_s8_row_pair_scalar(r0, r1, tw) }
    }

    #[inline(always)]
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
        // SAFETY: Caller guarantees `a` and `b` are valid for `tw` reads.
        unsafe { rows_eq_rgb_scalar(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: Caller guarantees `a` and `b` are valid for `tw` reads.
        unsafe { row_first_diff_x_rgb_scalar(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: Caller guarantees `a` and `b` are valid for `tw` reads.
        unsafe { row_last_diff_end_rgb_scalar(a, b, tw) }
    }

    #[inline(always)]
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4] {
        build_side_rep_words_scalar::<IS_LEFT>(bounds, bh, sx)
    }

    #[inline(always)]
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    ) {
        let tw = src.len();
        assert_eq!(dst_bgr.len(), tw * 3);
        let dst_bgr = &mut dst_bgr.as_chunks_mut::<3>().0[..tw];
        for (i, px) in (&src).into_iter().enumerate() {
            let bgr = &mut dst_bgr[i];
            bgr[0] = px.0.wrapping_sub(px.1).wrapping_sub(sub_sg[0]);
            bgr[1] = px.1.wrapping_sub(sub_sg[1]);
            bgr[2] = px.2.wrapping_sub(px.1).wrapping_sub(sub_sg[2]);
        }
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        assert_eq!(src_bgr.len(), tw * 3);
        for (i, out) in dst.iter_mut().enumerate() {
            let s = i * 3;
            let b_g = src_bgr[s].wrapping_add(add_sg[0]);
            let g = src_bgr[s + 1].wrapping_add(add_sg[1]);
            let r_g = src_bgr[s + 2].wrapping_add(add_sg[2]);
            out.write(Vec4u8(b_g.wrapping_add(g), g, r_g.wrapping_add(g), 0xFF));
        }
    }

    #[inline(always)]
    unsafe fn encode_sc_band<const SUB_BG: bool>(
        self,
        src_base: *const Vec4u8,
        stride_px: usize,
        tw: usize,
        bh: usize,
        pad_h: usize,
        tmpl_row: Option<*const Vec4u8>,
        solid_rgb: [u8; 3],
        mask_out: &mut [u8],
        dst: &mut [u8],
    ) -> usize {
        // SAFETY: Caller upholds all `encode_sc_band_tail_scalar` invariants.
        unsafe {
            encode_sc_band_tail_scalar::<SUB_BG>(
                src_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb, 0, mask_out, dst,
            )
        }
    }

    #[inline(always)]
    unsafe fn decode_sc_band<const SUB_BG: bool>(
        self,
        src: &[u8],
        mask_in: &[u8],
        dst_base: *mut MaybeUninit<Vec4u8>,
        stride_px: usize,
        tw: usize,
        bh: usize,
        pad_h: usize,
        tmpl_row: Option<*const Vec4u8>,
        solid_rgb: [u8; 3],
    ) -> usize {
        // SAFETY: Caller upholds all `decode_sc_band_tail_scalar` invariants.
        unsafe {
            decode_sc_band_tail_scalar::<SUB_BG>(
                src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb, 0,
            )
        }
    }
}

impl StripRansKernel for ScalarKernel {
    #[inline(always)]
    fn strip_rans_bgra_to_planes(
        self,
        img: ImagePointer<'_, Vec4u8>,
        x0: usize,
        y0: usize,
        tw: usize,
        th: usize,
        planes: &mut [[u8; MAX_PLANE_BYTES]; 3],
    ) {
        bgra_to_planes_scalar(img, x0, y0, tw, th, planes);
    }

    #[inline(always)]
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut StripRansEncScratch,
    ) -> [usize; 3] {
        forward_med_and_ctx_scalar(bh, pw, sc)
    }

    #[inline(always)]
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut StripRansEncScratch,
    ) -> ([u32; N_LANES], [usize; N_GROUPS]) {
        encode_32way_scalar(n_steps, sc)
    }

    #[inline(always)]
    fn strip_rans_decode_channels(
        self,
        bh: usize,
        pw: usize,
        init_states: [u32; N_LANES],
        group_streams: [&[u8]; N_GROUPS],
        esc_stream: &[u8],
        active_masks: [u8; 3],
        sc: &mut StripRansDecScratch,
    ) -> Result<()> {
        decode_channels_scalar(
            bh,
            pw,
            init_states,
            group_streams,
            esc_stream,
            active_masks,
            sc,
        )
    }

    #[inline(always)]
    unsafe fn strip_rans_planes_to_bgra<const STREAM: bool>(
        self,
        planes: &[[u8; MAX_PLANE_BYTES]; 3],
        const_alpha: u8,
        dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    ) {
        planes_to_bgra_scalar(planes, const_alpha, dst);
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
)))]
mod tier {
    use super::ScalarKernel;
    use crate::filtering::RowDiffKernel;
    use crate::filtering::arch::UnsafeWithRowKernel;
    use crate::filtering::arch::WithRowKernel;

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    pub(in crate::filtering) struct Tier;

    impl Tier {
        #[inline(always)]
        pub(in crate::filtering) fn detect() -> Self {
            Self
        }

        #[inline(always)]
        pub(in crate::filtering) const fn stream_align(self) -> usize {
            ScalarKernel::STREAM_ALIGN
        }

        #[inline(always)]
        pub(in crate::filtering) fn dispatch<V: WithRowKernel>(self, visitor: V) -> V::Output {
            visitor.call(ScalarKernel)
        }

        #[inline(never)]
        pub(in crate::filtering) fn dispatch_out_of_line<V: WithRowKernel>(
            self,
            visitor: V,
        ) -> V::Output {
            visitor.call(ScalarKernel)
        }

        /// # Safety
        /// Caller must uphold all safety preconditions required by `V::call`.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn dispatch_unsafe<V: UnsafeWithRowKernel>(
            self,
            visitor: V,
        ) -> V::Output {
            // SAFETY: Caller upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call(ScalarKernel) }
        }

        /// # Safety
        /// Caller must uphold all safety preconditions required by `V::call`.
        #[inline(never)]
        pub(in crate::filtering) unsafe fn dispatch_unsafe_out_of_line<V: UnsafeWithRowKernel>(
            self,
            visitor: V,
        ) -> V::Output {
            // SAFETY: Caller upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call(ScalarKernel) }
        }

        #[cfg(test)]
        pub(in crate::filtering) fn supported_tiers() -> Vec<Self> {
            vec![Self]
        }

        #[cfg(test)]
        pub(in crate::filtering) const fn label(self) -> &'static str {
            "scalar"
        }
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
)))]
pub(in crate::filtering) use tier::Tier;

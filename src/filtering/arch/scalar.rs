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
//! [`ScalarKernel`] is used as the baseline SSE2-only `x86_64` tier, the Miri
//! and non-`x86_64`/non-`aarch64` fallback backend, and the bit-exact test
//! reference for all SIMD kernels.

use std::mem::MaybeUninit;
use std::ptr;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_1bpp_scalar;
use crate::filtering::palette::decode_palette_2bpp_scalar;
use crate::filtering::palette::decode_palette_4bpp_scalar;
use crate::filtering::palette::decode_palette_8bpp_scalar;
use crate::filtering::palette::pack_palette_indices_scalar;
use crate::filtering::palette::scan_bimodal_row_scalar;
use crate::filtering::palette::validate_palette_indices_scalar;
use crate::filtering::scroll;
use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
use crate::vec4u8::Vec4u8;

#[cfg_attr(
    not(any(
        test,
        miri,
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

/// Portable scalar reference implementation of [`RowKernel`], also used as the
/// baseline `x86-64` (SSE2-only) and Miri backend.
#[cfg_attr(
    not(any(
        test,
        miri,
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

impl RowKernel for ScalarKernel {
    const STREAM_ALIGN: usize = 1;

    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        let tw = src.len();
        debug_assert_eq!(dst_bgr.len(), tw * 3);
        debug_assert!(!HAS_ALPHA || dst_alpha.len() == tw);
        for (i, bgr) in dst_bgr.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            // SAFETY: `i < tw == src.len()`.
            let px = unsafe { src.ptr().add(i).read() };
            bgr[0] = px.0.wrapping_sub(px.1);
            bgr[1] = px.1;
            bgr[2] = px.2.wrapping_sub(px.1);
            if HAS_ALPHA {
                dst_alpha[i] = px.3;
            }
        }
    }

    #[inline(always)]
    fn row_sub3_forward_and_sads(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        let len = cur.len();
        debug_assert_eq!(dst.len(), len);
        let mut s_none = 0u64;
        let mut s_sub = 0u64;
        for j in 0..len {
            let c = cur[j];
            let p = if j >= 3 { cur[j - 3] } else { 0 };
            let sub = c.wrapping_sub(p);
            dst[j] = sub;
            s_none += u64::from((c as i8).unsigned_abs());
            s_sub += u64::from((sub as i8).unsigned_abs());
        }
        (s_none, s_sub)
    }

    #[inline(always)]
    fn row_up_forward_and_sads_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        let len = cur.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst_up.len(), len);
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
            s_none += u64::from((c as i8).unsigned_abs());
            s_sub += u64::from((sub as i8).unsigned_abs());
            s_up += u64::from((up as i8).unsigned_abs());
            s_su += u64::from((su as i8).unsigned_abs());
        }
        [s_none, s_sub, s_up, s_su]
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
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
        debug_assert_eq!(dst.len(), len);
        for j in 0..len {
            let p = if j >= 3 { dst[j - 3] } else { 0 };
            dst[j] = src[j].wrapping_add(p);
        }
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        for j in 0..len {
            dst[j] = src[j].wrapping_add(prev[j]);
        }
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        debug_assert!(len.is_multiple_of(3));
        let mut acc = [0u8; 3];
        for j in 0..len {
            let ch = j % 3;
            acc[ch] = acc[ch].wrapping_add(src[j]);
            dst[j] = acc[ch].wrapping_add(prev[j]);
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
        debug_assert_eq!(src_bgr.len(), tw * 3);
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        for (i, out) in dst.iter_mut().enumerate() {
            let s = i * 3;
            let g = src_bgr[s + 1];
            let a = if CONST_ALPHA {
                const_alpha
            } else {
                alpha_row[i]
            };
            out.write(Vec4u8(
                src_bgr[s].wrapping_add(g),
                g,
                src_bgr[s + 2].wrapping_add(g),
                a,
            ));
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
        debug_assert_eq!(filt_bgr.len(), row_b);
        debug_assert_eq!(prev_bgr.len(), row_b);
        debug_assert!(!WRITE_DEC || cur_dec.len() == row_b);
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        for (i, out) in dst.iter_mut().enumerate() {
            let s = i * 3;
            let db = filt_bgr[s].wrapping_add(prev_bgr[s]);
            let dg = filt_bgr[s + 1].wrapping_add(prev_bgr[s + 1]);
            let dr = filt_bgr[s + 2].wrapping_add(prev_bgr[s + 2]);
            if WRITE_DEC {
                cur_dec[s] = db;
                cur_dec[s + 1] = dg;
                cur_dec[s + 2] = dr;
            }
            let a = if CONST_ALPHA {
                const_alpha
            } else {
                alpha_row[i]
            };
            out.write(Vec4u8(db.wrapping_add(dg), dg, dr.wrapping_add(dg), a));
        }
    }

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        dst.fill(MaybeUninit::new(pixel));
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: `src` and `dst` have equal lengths and cannot overlap.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<Vec4u8>(), src.len());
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
        debug_assert_eq!(src.len(), tw);
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        for (i, (out, &px)) in dst.iter_mut().zip(src).enumerate() {
            let a = if CONST_ALPHA {
                const_alpha
            } else {
                alpha_row[i]
            };
            out.write(Vec4u8(px.0, px.1, px.2, a));
        }
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        debug_assert!(CONST_ALPHA || alpha_row.len() == pixels.len());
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
        data[1..].iter().all(|&b| b == first).then_some(first)
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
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
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        for j in 0..len {
            dst[j] = cur[j].wrapping_sub(prev[j]);
        }
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
        let mut acc = 0u8;
        for j in 0..len {
            acc = acc.wrapping_add(src[j]);
            dst[j] = acc;
        }
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        let n = src.len();
        debug_assert_eq!(shadow.len(), n);
        let src_p = src.ptr();
        let mut first = usize::MAX;
        let mut last_end = 0usize;
        for (j, dst) in shadow.iter_mut().enumerate() {
            // SAFETY: `j < shadow.len() == src.len()`.
            let s = unsafe { src_p.add(j).read() };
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
    fn fence_stream(self) {}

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
            let cpx = unsafe { curr.add(i).read() };
            let ppx = unsafe { prev.add(i).read() };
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
            let cpx = unsafe { curr.add(i).read() };
            let ppx = unsafe { prev.add(i).read() };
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
            let cpx = unsafe { curr.add(i).read() };
            let pspx = unsafe { prev_src.add(i).read() };
            let c = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
            let ps = u32::from_le_bytes([pspx.0, pspx.1, pspx.2, pspx.3]) & mask;
            if c == ps {
                ok += 1;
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
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: Caller guarantees non-overlapping readable `src` and writable `dst`.
        unsafe { ptr::copy_nonoverlapping(src, dst, len) };
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
        unsafe { scan_bimodal_row_scalar(row_ptr, tw) }
    }
}

#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod tier {
    use std::borrow::Cow;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::AtomicUsize;

    use super::ScalarKernel;
    use crate::buffer_pointer::BufferPointer;
    use crate::filtering::RowKernel;
    use crate::filtering::decode::DecodeCacheCtx;
    use crate::filtering::decode::FrameRows;
    use crate::filtering::decode::Step2HitCtx;
    use crate::filtering::phase_a::PhaseAQuadHashes;
    use crate::filtering::phase_a::PhaseASchedule;
    use crate::filtering::phase_a::ScanSubBand;
    use crate::filtering::phase_a::ShadowRows;
    use crate::filtering::tile_cache::SlotScans;
    use crate::filtering::tile_cache::SyncL1Slots;
    use crate::filtering::tile_cache::ValidatedCacheHit;
    use crate::filtering::tile_hash::RectScanMeta;
    use crate::prelude::*;
    use crate::serialization::framing::CompressedTile;
    use crate::serialization::framing::CopyRect;
    use crate::serialization::framing::LeafPayload;
    use crate::serialization::framing::TileRect;
    use crate::sharding_compression::CompressorWorkerState;
    use crate::sharding_compression::DecompressorWorkerState;
    use crate::vec4u8::Vec4u8;

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    pub(in crate::filtering) struct Tier;

    impl Tier {
        #[inline(always)]
        pub(in crate::filtering) const fn detect() -> Self {
            Self
        }

        #[inline(always)]
        pub(in crate::filtering) const fn stream_align(self) -> usize {
            1
        }

        #[inline(always)]
        pub(in crate::filtering) fn filter_aos_zstd_leaf<const HAS_ALPHA: bool>(
            self,
            aos: BufferPointer<Vec4u8>,
            stride_px: usize,
            rect: TileRect,
            state: &mut CompressorWorkerState,
        ) -> LeafPayload {
            crate::filtering::encode::filter_aos_zstd_leaf_with::<ScalarKernel, HAS_ALPHA>(
                ScalarKernel,
                aos,
                stride_px,
                rect,
                state,
            )
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::encode::filter_alpha_from_bgra_with`]
        /// preconditions.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn filter_alpha_from_bgra(
            self,
            src: *const Vec4u8,
            stride_px: usize,
            tw: usize,
            th: usize,
            alpha_rows: &mut Vec<u8>,
            filt_alpha: &mut Vec<u8>,
        ) -> Option<u8> {
            // SAFETY: By this method's `# Safety` contract, the caller upholds
            // every precondition of `crate::filtering::encode::filter_alpha_from_bgra_with`.
            unsafe {
                crate::filtering::encode::filter_alpha_from_bgra_with(
                    ScalarKernel,
                    src,
                    stride_px,
                    tw,
                    th,
                    alpha_rows,
                    filt_alpha,
                )
            }
        }

        #[inline(never)]
        pub(in crate::filtering) fn is_bimodal_text_safe(
            self,
            aos: BufferPointer<Vec4u8>,
            stride_px: usize,
            rect: TileRect,
        ) -> bool {
            crate::filtering::palette::is_bimodal_text_safe_with(ScalarKernel, aos, stride_px, rect)
        }

        #[inline(always)]
        pub(in crate::filtering) fn pack_palette_indices(
            self,
            indices: &[u8],
            n_colors: usize,
            packed: &mut [u8],
        ) -> usize {
            ScalarKernel.pack_palette_indices(indices, n_colors, packed)
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::decode::unfilter_tiles_worker_with`] invariants.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn unfilter_tiles_worker<'a, F>(
            self,
            has_alpha: bool,
            tile_rects: &[TileRect],
            frame: &FrameRows,
            claimed: &[AtomicBool],
            completed: &AtomicUsize,
            first_err: &Mutex<Option<anyhow::Error>>,
            cache_ctx: Option<&DecodeCacheCtx>,
            next_tile: &F,
            state: &mut DecompressorWorkerState,
        ) where
            F: Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
        {
            // SAFETY: Caller upholds validated-frame and disjoint-tile invariants.
            unsafe {
                if has_alpha {
                    crate::filtering::decode::unfilter_tiles_worker_with::<ScalarKernel, true, F>(
                        ScalarKernel,
                        self,
                        tile_rects,
                        frame,
                        claimed,
                        completed,
                        first_err,
                        cache_ctx,
                        next_tile,
                        state,
                    );
                } else {
                    crate::filtering::decode::unfilter_tiles_worker_with::<ScalarKernel, false, F>(
                        ScalarKernel,
                        self,
                        tile_rects,
                        frame,
                        claimed,
                        completed,
                        first_err,
                        cache_ctx,
                        next_tile,
                        state,
                    );
                }
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::decode::blit_hits_worker_with`] invariants.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn blit_hits_worker(
            self,
            l1_slots: &SyncL1Slots,
            hits: &[ValidatedCacheHit],
            tile_rects: &[TileRect],
            frame: &FrameRows,
            next_hit: &AtomicUsize,
        ) {
            // SAFETY: Caller upholds validated-hit and disjoint-tile invariants.
            unsafe {
                crate::filtering::decode::blit_hits_worker_with(
                    ScalarKernel,
                    l1_slots,
                    hits,
                    tile_rects,
                    frame,
                    next_hit,
                );
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::decode::resolve_hits_worker_with`] invariants.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn resolve_hits_worker(
            self,
            has_alpha: bool,
            ctx: &Step2HitCtx<'_>,
            tile_rects: &[TileRect],
            frame: &FrameRows,
            next_job: &AtomicUsize,
            first_err: &Mutex<Option<anyhow::Error>>,
            state: &mut DecompressorWorkerState,
        ) {
            // SAFETY: Caller upholds Step-2 disjoint-slot and disjoint-tile invariants.
            unsafe {
                if has_alpha {
                    crate::filtering::decode::resolve_hits_worker_with::<ScalarKernel, true>(
                        ScalarKernel,
                        self,
                        ctx,
                        tile_rects,
                        frame,
                        next_job,
                        first_err,
                        state,
                    );
                } else {
                    crate::filtering::decode::resolve_hits_worker_with::<ScalarKernel, false>(
                        ScalarKernel,
                        self,
                        ctx,
                        tile_rects,
                        frame,
                        next_job,
                        first_err,
                        state,
                    );
                }
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::decode::unfilter_aos_zstd_rows_with`] invariants.
        #[inline(never)]
        pub(in crate::filtering) unsafe fn unfilter_aos_zstd_rows<
            const STREAM: bool,
            const CONST_ALPHA: bool,
        >(
            self,
            predictors: &[u8],
            filt_bgr: &[u8],
            alpha_filt: &[u8],
            const_alpha: u8,
            frame: &FrameRows,
            x0: usize,
            y0: usize,
            tw: usize,
            th: usize,
            dec_row_a: &mut [u8],
            dec_row_b: &mut [u8],
            alpha_row_a: &mut [u8],
            alpha_row_b: &mut [u8],
        ) {
            // SAFETY: Caller upholds validated-frame and disjoint-rect invariants;
            // `ScalarKernel::STREAM_ALIGN == 1` never issues streaming stores.
            unsafe {
                crate::filtering::decode::unfilter_aos_zstd_rows_with::<
                    ScalarKernel,
                    false,
                    CONST_ALPHA,
                >(
                    ScalarKernel,
                    predictors,
                    filt_bgr,
                    alpha_filt,
                    const_alpha,
                    frame,
                    x0,
                    y0,
                    tw,
                    th,
                    dec_row_a,
                    dec_row_b,
                    alpha_row_a,
                    alpha_row_b,
                );
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::decode::decode_jpeg_alpha_rows_with`] invariants.
        #[inline(never)]
        pub(in crate::filtering) unsafe fn decode_jpeg_alpha_rows<
            const STREAM: bool,
            const CONST_ALPHA: bool,
        >(
            self,
            a_filt: &[u8],
            const_alpha: u8,
            jpeg_rows: &[Vec4u8],
            frame: &FrameRows,
            x0: usize,
            y0: usize,
            tw: usize,
            th: usize,
            alpha_row_a: &mut Vec<u8>,
            alpha_row_b: &mut Vec<u8>,
        ) {
            // SAFETY: Caller upholds validated-frame and disjoint-rect invariants;
            // `ScalarKernel::STREAM_ALIGN == 1` never issues streaming stores.
            unsafe {
                crate::filtering::decode::decode_jpeg_alpha_rows_with::<
                    ScalarKernel,
                    false,
                    CONST_ALPHA,
                >(
                    ScalarKernel,
                    a_filt,
                    const_alpha,
                    jpeg_rows,
                    frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a,
                    alpha_row_b,
                );
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::decode::decode_jpeg_alpha_rows_in_place_with`] invariants.
        #[inline(never)]
        pub(in crate::filtering) unsafe fn decode_jpeg_alpha_rows_in_place<
            const CONST_ALPHA: bool,
        >(
            self,
            a_filt: &[u8],
            const_alpha: u8,
            frame: &FrameRows,
            x0: usize,
            y0: usize,
            tw: usize,
            th: usize,
            alpha_row_a: &mut Vec<u8>,
            alpha_row_b: &mut Vec<u8>,
        ) {
            // SAFETY: Caller upholds validated-frame, initialized-BGRX, and disjoint-rect invariants.
            unsafe {
                crate::filtering::decode::decode_jpeg_alpha_rows_in_place_with::<
                    ScalarKernel,
                    CONST_ALPHA,
                >(
                    ScalarKernel,
                    a_filt,
                    const_alpha,
                    frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a,
                    alpha_row_b,
                );
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::phase_a::copy_and_scan_rect_to_shadow_with`] invariants.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn copy_and_scan_rect_to_shadow<const HAS_ALPHA: bool>(
            self,
            src: BufferPointer<u8>,
            shadow: &ShadowRows,
            stride: usize,
            rect: TileRect,
        ) -> RectScanMeta {
            // SAFETY: Caller upholds disjoint-rect shadow invariants.
            unsafe {
                crate::filtering::phase_a::copy_and_scan_rect_to_shadow_with::<
                    ScalarKernel,
                    HAS_ALPHA,
                >(ScalarKernel, src, shadow, stride, rect)
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::phase_a::diff_and_update_worker_with`] invariants.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn diff_and_update_worker(
            self,
            has_alpha: bool,
            data: BufferPointer<u8>,
            aos: BufferPointer<Vec4u8>,
            shadow: &ShadowRows,
            width: usize,
            stride: usize,
            stride_px: usize,
            n_qx: usize,
            sub_bands: &[ScanSubBand],
            dirty_slots: &[AtomicU32],
            slot_scans: Option<&SlotScans>,
            cache_non_empty: bool,
            quad_hashes: Option<&PhaseAQuadHashes>,
            schedule: &PhaseASchedule<'_>,
            worker_idx: usize,
        ) {
            // SAFETY: Caller upholds disjoint-band shadow invariants.
            unsafe {
                if has_alpha {
                    crate::filtering::phase_a::diff_and_update_worker_with::<ScalarKernel, true>(
                        ScalarKernel,
                        data,
                        aos,
                        shadow,
                        width,
                        stride,
                        stride_px,
                        n_qx,
                        sub_bands,
                        dirty_slots,
                        slot_scans,
                        cache_non_empty,
                        quad_hashes,
                        schedule,
                        worker_idx,
                    );
                } else {
                    crate::filtering::phase_a::diff_and_update_worker_with::<ScalarKernel, false>(
                        ScalarKernel,
                        data,
                        aos,
                        shadow,
                        width,
                        stride,
                        stride_px,
                        n_qx,
                        sub_bands,
                        dirty_slots,
                        slot_scans,
                        cache_non_empty,
                        quad_hashes,
                        schedule,
                        worker_idx,
                    );
                }
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::phase_a::diff_and_update_scroll_worker_with`] invariants.
        #[inline(never)]
        pub(in crate::filtering) unsafe fn diff_and_update_scroll_worker(
            self,
            has_alpha: bool,
            data: BufferPointer<u8>,
            aos: BufferPointer<Vec4u8>,
            shadow: &ShadowRows,
            width: usize,
            stride: usize,
            stride_px: usize,
            n_qx: usize,
            sub_bands: &[ScanSubBand],
            sr: CopyRect,
            dirty_slots: &[AtomicU32],
            slot_scans: Option<&SlotScans>,
            cache_non_empty: bool,
            next_sub: &AtomicUsize,
        ) {
            // SAFETY: Caller upholds disjoint-band and scroll-band invariants.
            unsafe {
                if has_alpha {
                    crate::filtering::phase_a::diff_and_update_scroll_worker_with::<
                        ScalarKernel,
                        true,
                    >(
                        ScalarKernel,
                        data,
                        aos,
                        shadow,
                        width,
                        stride,
                        stride_px,
                        n_qx,
                        sub_bands,
                        sr,
                        dirty_slots,
                        slot_scans,
                        cache_non_empty,
                        next_sub,
                    );
                } else {
                    crate::filtering::phase_a::diff_and_update_scroll_worker_with::<
                        ScalarKernel,
                        false,
                    >(
                        ScalarKernel,
                        data,
                        aos,
                        shadow,
                        width,
                        stride,
                        stride_px,
                        n_qx,
                        sub_bands,
                        sr,
                        dirty_slots,
                        slot_scans,
                        cache_non_empty,
                        next_sub,
                    );
                }
            }
        }

        #[cfg(test)]
        pub(in crate::filtering) unsafe fn diff_and_update_strip<const HAS_ALPHA: bool>(
            self,
            aos: BufferPointer<Vec4u8>,
            shadow: &ShadowRows,
            stride_px: usize,
            rect: TileRect,
        ) -> bool {
            // SAFETY: Caller upholds disjoint-rect shadow invariants.
            unsafe {
                crate::filtering::phase_a::diff_and_update_strip_with::<ScalarKernel, HAS_ALPHA>(
                    ScalarKernel,
                    aos,
                    shadow,
                    stride_px,
                    rect,
                )
            }
        }

        #[cfg(test)]
        pub(in crate::filtering) unsafe fn diff_and_update_row_band_2d<const HAS_ALPHA: bool>(
            self,
            data: BufferPointer<u8>,
            aos: BufferPointer<Vec4u8>,
            shadow: &ShadowRows,
            width: usize,
            stride: usize,
            y0: usize,
            y1: usize,
            dirty_slots: &[AtomicU32],
        ) {
            let ctx = crate::filtering::phase_a::ActiveRowBandCtx {
                data,
                aos,
                shadow,
                width,
                stride,
                y0,
                y1,
                slot_base: 0,
                dirty_slots,
                slot_scans: None,
                cache_non_empty: false,
            };
            // SAFETY: Caller upholds disjoint-row shadow invariants.
            unsafe {
                crate::filtering::phase_a::diff_and_update_row_band_2d_with::<
                    ScalarKernel,
                    HAS_ALPHA,
                >(ScalarKernel, &ctx);
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::scroll::detect_copy_rects_in_band_with`] invariants.
        #[inline(never)]
        pub(in crate::filtering) unsafe fn detect_copy_rects_in_band<const HAS_ALPHA: bool>(
            self,
            aos: BufferPointer<Vec4u8>,
            prev: &[Vec4u8],
            width: usize,
            stride_px: usize,
            band_y0: usize,
            band_y1: usize,
            hints: &crate::filtering::scroll::FrameHints,
            out: &mut Vec<CopyRect>,
        ) -> crate::filtering::scroll::BandActivityMasks {
            // SAFETY: Caller upholds band and buffer bounds invariants.
            unsafe {
                crate::filtering::scroll::detect_copy_rects_in_band_with::<ScalarKernel, HAS_ALPHA>(
                    ScalarKernel,
                    aos,
                    prev,
                    width,
                    stride_px,
                    band_y0,
                    band_y1,
                    hints,
                    out,
                )
            }
        }

        /// # Safety
        /// Caller must uphold [`crate::filtering::scroll::copy_strided_rows_stream_with`] invariants.
        #[inline(always)]
        pub(in crate::filtering) unsafe fn copy_strided_rows_stream(
            self,
            src: *const u8,
            dst: *mut u8,
            rows: usize,
            row_len: usize,
            step: isize,
            pf_src: bool,
        ) {
            // SAFETY: Caller upholds disjoint-row and buffer bounds invariants.
            unsafe {
                crate::filtering::scroll::copy_strided_rows_temporal(
                    src, dst, rows, row_len, step, pf_src,
                );
            }
        }

        #[cfg(test)]
        pub(in crate::filtering) fn supported_tiers() -> Vec<Self> {
            vec![Self]
        }
    }

    #[cfg(test)]
    pub(in crate::filtering) fn verify_all_supported_kernels() -> Vec<Tier> {
        crate::filtering::tests::verify_kernel_matches_scalar(ScalarKernel, "scalar");
        vec![Tier]
    }
}

#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(in crate::filtering) use tier::Tier;
#[cfg(all(
    test,
    any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))),
))]
pub(in crate::filtering) use tier::verify_all_supported_kernels;

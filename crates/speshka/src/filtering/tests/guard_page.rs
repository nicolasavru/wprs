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

//! Hardware `mmap` `PROT_NONE` guard-page bounds tests for every host-supported
//! SIMD [`RowKernel`] operation.
//!
//! Places source and destination buffers flush against both trailing and leading
//! `PROT_NONE` pages (`PROT_NONE | RW | PROT_NONE`) so any 1-byte over-read,
//! under-read, over-write, or under-write faults immediately with `SIGSEGV`.

use std::mem::MaybeUninit;
use std::ptr;
use std::slice;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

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
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::tile_cache::SlotScans;
use crate::filtering::tile_hash;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::format::SUBTILE_W;
use crate::format::TileRect;
use crate::format::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

/// Placement of a sub-slice inside [`GuardPageBuf`]'s RW window.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(in crate::filtering) enum Placement {
    /// Ends flush against the trailing `PROT_NONE` page (`rw_end - len`).
    FlushEnd,
    /// Starts flush against the leading `PROT_NONE` page (`rw_start`).
    FlushStart,
    /// Starts at `rw_start + offset` near the leading `PROT_NONE` page.
    StartOffset(usize),
    /// Ends at `rw_end - slack` near the trailing `PROT_NONE` page, with
    /// trailing slack bytes filled with [`SENTINEL_BYTE`].
    EndWithSlack(usize),
}

/// Anonymous Linux `mmap` mapping laid out as
/// `[ PROT_NONE (1 page) | RW (N pages) | PROT_NONE (1 page) ]` with an RAII
/// `Drop` guard that unmaps the entire region.
pub(in crate::filtering) struct GuardPageBuf {
    // Safety invariant: `base` is non-null and was returned by `libc::mmap`
    // with length `total_len == rw_len + 2 * page_size`; pages `[0, page_size)`
    // and `[page_size + rw_len, total_len)` are `PROT_NONE`; `[page_size,
    // page_size + rw_len)` is mapped `PROT_READ | PROT_WRITE` and exclusively
    // owned by `self`.
    base: *mut u8,
    total_len: usize,
    page_size: usize,
    rw_len: usize,
}

impl GuardPageBuf {
    pub(in crate::filtering) fn new(min_bytes: usize) -> Self {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no pointer arguments or aliasing
        // preconditions and returns the system page size or `-1` on error.
        let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        assert!(raw_ps > 0, "sysconf(_SC_PAGESIZE) failed: {raw_ps}");
        let page_size = raw_ps as usize;
        let data_pages = min_bytes.div_ceil(page_size).max(1);
        let rw_len = data_pages
            .checked_mul(page_size)
            .expect("guard RW length overflow");
        let total_len = rw_len
            .checked_add(page_size * 2)
            .expect("guard total length overflow");

        // SAFETY: Anonymous private mapping with `fd = -1`, `offset = 0`, and
        // non-zero page-multiple `total_len`. Return value is validated against
        // `MAP_FAILED` and null immediately below before any pointer use.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                total_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw, libc::MAP_FAILED, "mmap failed for {total_len} bytes");
        assert!(!raw.is_null(), "mmap returned null");

        // Construct RAII guard before `mprotect` so any panic still calls `munmap`.
        let guard = Self {
            base: raw.cast::<u8>(),
            total_len,
            page_size,
            rw_len,
        };

        // SAFETY: `guard.base` is page-aligned and `[guard.base, guard.base + page_size)`
        // lies strictly inside the `mmap` allocation.
        let rc_lead = unsafe { libc::mprotect(guard.base.cast(), page_size, libc::PROT_NONE) };
        assert_eq!(rc_lead, 0, "mprotect leading guard page failed");

        // SAFETY: `page_size + rw_len` is page-aligned and
        // `[guard.base + page_size + rw_len, guard.base + total_len)` lies strictly
        // inside the `mmap` allocation.
        let rc_trail = unsafe {
            libc::mprotect(
                guard.base.add(page_size + rw_len).cast(),
                page_size,
                libc::PROT_NONE,
            )
        };
        assert_eq!(rc_trail, 0, "mprotect trailing guard page failed");

        guard
    }

    fn rw_slice(&self) -> &[u8] {
        // SAFETY:
        // Operation: `slice::from_raw_parts` over the RW interior of `self`.
        // Evidence: By `GuardPageBuf`'s safety invariant, `self.base.add(self.page_size)`
        // is non-null, page-aligned, readable and initialized (zero-filled by Linux
        // `MAP_ANONYMOUS`) for `self.rw_len` bytes within one live mapping, and `&self`
        // prevents mutation for `'_`.
        unsafe { slice::from_raw_parts(self.base.add(self.page_size), self.rw_len) }
    }

    fn rw_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut` over the RW interior of `self`.
        // Evidence: By `GuardPageBuf`'s safety invariant, `self.base.add(self.page_size)`
        // is non-null, page-aligned, readable/writable and initialized for `self.rw_len`
        // bytes within one live mapping, and `&mut self` grants exclusive access for `'_`.
        unsafe { slice::from_raw_parts_mut(self.base.add(self.page_size), self.rw_len) }
    }

    fn offset_for(&self, len: usize, placement: Placement) -> usize {
        assert!(
            len <= self.rw_len,
            "requested len {len} exceeds guard RW size {}",
            self.rw_len
        );
        match placement {
            Placement::FlushEnd => self.rw_len - len,
            Placement::FlushStart => 0,
            Placement::StartOffset(off) => {
                assert!(
                    off + len <= self.rw_len,
                    "StartOffset({off}) + len {len} exceeds {}",
                    self.rw_len
                );
                off
            },
            Placement::EndWithSlack(slack) => {
                assert!(
                    slack + len <= self.rw_len,
                    "EndWithSlack({slack}) + len {len} exceeds {}",
                    self.rw_len
                );
                self.rw_len - len - slack
            },
        }
    }

    /// Places a mutable byte slice of length `len` according to `placement` and
    /// fills it with `fill` (plus [`SENTINEL_BYTE`] in any trailing slack for
    /// [`Placement::EndWithSlack`]).
    pub(in crate::filtering) fn place_bytes_mut(
        &mut self,
        len: usize,
        placement: Placement,
        fill: u8,
    ) -> &mut [u8] {
        let off = self.offset_for(len, placement);
        let rw = self.rw_slice_mut();
        if let Placement::EndWithSlack(slack) = placement {
            rw[off + len..off + len + slack].fill(SENTINEL_BYTE);
        }
        let s = &mut rw[off..off + len];
        s.fill(fill);
        s
    }

    /// Copies `src` into the guard-page buffer according to `placement` and
    /// returns the positioned slice.
    pub(in crate::filtering) fn place_bytes_from(
        &mut self,
        src: &[u8],
        placement: Placement,
    ) -> &[u8] {
        let off = self.offset_for(src.len(), placement);
        let rw = self.rw_slice_mut();
        let s = &mut rw[off..off + src.len()];
        s.copy_from_slice(src);
        &*s
    }

    /// Copies `src` pixels into the guard-page buffer according to `placement`.
    pub(in crate::filtering) fn place_pixels_from(
        &mut self,
        src: &[Vec4u8],
        placement: Placement,
    ) -> &[Vec4u8] {
        bytemuck::cast_slice(self.place_bytes_from(bytemuck::cast_slice(src), placement))
    }

    /// Copies `src` pixels into a mutable guard-page slice according to `placement`.
    pub(in crate::filtering) fn place_pixels_mut_from(
        &mut self,
        src: &[Vec4u8],
        placement: Placement,
    ) -> &mut [Vec4u8] {
        let bytes = bytemuck::cast_slice::<Vec4u8, u8>(src);
        let off = self.offset_for(bytes.len(), placement);
        let rw = self.rw_slice_mut();
        if let Placement::EndWithSlack(slack) = placement {
            rw[off + bytes.len()..off + bytes.len() + slack].fill(SENTINEL_BYTE);
        }
        let s = &mut rw[off..off + bytes.len()];
        s.copy_from_slice(bytes);
        bytemuck::cast_slice_mut(s)
    }

    /// Prepares a `&mut [MaybeUninit<Vec4u8>]` destination slice of `tw` pixels
    /// poisoned with `0xCC` bytes (and [`SENTINEL_BYTE`] in trailing slack if
    /// [`Placement::EndWithSlack`]).
    fn place_pixels_uninit(
        &mut self,
        tw: usize,
        placement: Placement,
    ) -> &mut [MaybeUninit<Vec4u8>] {
        const {
            assert!(std::mem::size_of::<MaybeUninit<Vec4u8>>() == 4);
            assert!(std::mem::align_of::<MaybeUninit<Vec4u8>>() == 1);
        }
        let bytes = self.place_bytes_mut(tw * 4, placement, 0xCC);
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut` reinterpreting `tw * 4` writable
        // bytes as `tw` `MaybeUninit<Vec4u8>` elements.
        // Evidence: `bytes` is a live exclusive `&mut [u8]` of length `tw * 4`,
        // `MaybeUninit<Vec4u8>` has size 4 and align 1 (const-asserted), and
        // lifetime is tied to `bytes` (`&mut self`).
        unsafe { slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<Vec4u8>>(), tw) }
    }

    /// Verifies that trailing slack bytes for [`Placement::EndWithSlack`] were
    /// not modified.
    pub(in crate::filtering) fn check_end_slack(&self, slack: usize, ctx: &str) {
        let rw = self.rw_slice();
        let tail = &rw[self.rw_len - slack..];
        if let Some((i, &b)) = tail.iter().enumerate().find(|&(_, &b)| b != SENTINEL_BYTE) {
            panic!(
                "{ctx}: trailing slack byte +{i} clobbered (got {b:#x}, expected {SENTINEL_BYTE:#x})"
            );
        }
    }

    /// Returns the positioned byte slice written at `(len, placement)`.
    pub(in crate::filtering) fn view_bytes(&self, len: usize, placement: Placement) -> &[u8] {
        let off = self.offset_for(len, placement);
        &self.rw_slice()[off..off + len]
    }

    /// Returns the positioned pixel slice written at `(tw, placement)`.
    fn view_pixels(&self, tw: usize, placement: Placement) -> &[Vec4u8] {
        bytemuck::cast_slice(self.view_bytes(tw * 4, placement))
    }
}

impl Drop for GuardPageBuf {
    fn drop(&mut self) {
        // SAFETY: By `GuardPageBuf`'s safety invariant, `self.base` and
        // `self.total_len` match the exact `mmap` allocation owned exclusively by `self`.
        let rc = unsafe { libc::munmap(self.base.cast(), self.total_len) };
        if !std::thread::panicking() {
            assert_eq!(rc, 0, "munmap failed");
        }
    }
}

fn fill_pattern_pixels(tw: usize, seed: usize) -> Vec<Vec4u8> {
    (0..tw)
        .map(|i| {
            let k = (i * 37 + tw * 13 + seed * 19 + 5) as u32;
            Vec4u8(
                ((k * 11 + 3) & 0xFF) as u8,
                ((k * 23 + 17) & 0xFF) as u8,
                ((k * 41 + 9) & 0xFF) as u8,
                ((k * 19 + 7) & 0xFF) as u8,
            )
        })
        .collect()
}

fn fill_pattern_bytes(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(53).wrapping_add(len * 11 + seed * 29 + 7)) & 0xFF) as u8)
        .collect()
}

/// Computes a `Placement` for `dst` of `byte_len` bytes that guarantees
/// 64-byte alignment when `stream` is `true` while staying flush against (or
/// within `< 64` sentinel-checked bytes of) the guard page.
fn stream_dst_placement(byte_len: usize, base: Placement, stream: bool) -> (Placement, usize) {
    if !stream {
        return (base, 0);
    }
    match base {
        Placement::FlushStart => (Placement::FlushStart, 0),
        Placement::FlushEnd => {
            let slack = (64 - (byte_len & 63)) & 63;
            if slack == 0 {
                (Placement::FlushEnd, 0)
            } else {
                (Placement::EndWithSlack(slack), slack)
            }
        },
        other => (other, 0),
    }
}

fn verify_kernel_guard_pages<K: RowKernel>(kernel: K, tier_name: &str) {
    let mut g_src0 = GuardPageBuf::new(4096);
    let mut g_src1 = GuardPageBuf::new(4096);
    let mut g_src2 = GuardPageBuf::new(4096);
    let mut g_dst0 = GuardPageBuf::new(4096);
    let mut g_dst1 = GuardPageBuf::new(4096);

    let placements = [Placement::FlushEnd, Placement::FlushStart];

    // 1. Every pixel- and byte-row AoS / diff / scan / merge / splat / unpack kernel
    //    across widths `0..=130`, flush against both trailing and leading `PROT_NONE` pages.
    for tw in 0..=130usize {
        let row_b = tw * 3;
        let raw0 = fill_pattern_pixels(tw, 1);
        let raw1 = fill_pattern_pixels(tw, 2);
        let alpha_in = fill_pattern_bytes(tw, 3);
        let mut bgr0_ref = vec![0u8; row_b];
        let mut alp0_ref = vec![0u8; tw];
        let mut bgr1_ref = vec![0u8; row_b];
        let mut alp1_ref = vec![0u8; tw];
        {
            let p0 = raw0.as_ptr();
            let p1 = raw1.as_ptr();
            // SAFETY: `raw0` and `raw1` stay live for this scope.
            let bp0 = unsafe { BufferPointer::new(&p0, tw) };
            let bp1 = unsafe { BufferPointer::new(&p1, tw) };
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_ref, &mut alp0_ref);
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_ref, &mut alp1_ref);
        }

        let mut sub_ref = vec![0u8; row_b];
        let sads_r0_ref = ScalarKernel.row_sub3_forward_and_sads(&bgr0_ref, &mut sub_ref);
        let mut up_ref = vec![0u8; row_b];
        let sads_all4_ref =
            ScalarKernel.row_up_forward_and_sads_all4(&bgr1_ref, &bgr0_ref, &mut up_ref);
        let mut subup_ref = up_ref.clone();
        ScalarKernel.row_sub3_forward_in_place(&mut subup_ref);

        let mut sub1_ref = vec![0u8; tw];
        ScalarKernel.row_sub1_forward(&alp0_ref, &mut sub1_ref);
        let mut up1_ref = vec![0u8; tw];
        ScalarKernel.row_up_forward(&alp1_ref, &alp0_ref, &mut up1_ref);

        let mut merge_var_ref = vec![MaybeUninit::uninit(); tw];
        let mut merge_const_ref = vec![MaybeUninit::uninit(); tw];
        // SAFETY: Slices have length `tw`; `STREAM = false` requires no alignment.
        unsafe {
            ScalarKernel.merge_bgrx_alpha_row::<false, false>(
                &raw0,
                &alpha_in,
                0,
                &mut merge_var_ref,
            );
            ScalarKernel.merge_bgrx_alpha_row::<false, true>(
                &raw0,
                &[],
                0xC3,
                &mut merge_const_ref,
            );
        }
        let merge_var_exp: Vec<Vec4u8> = merge_var_ref
            .iter()
            .map(|m| {
                // SAFETY: `ScalarKernel::merge_bgrx_alpha_row` initialized every slot.
                unsafe { m.assume_init() }
            })
            .collect();
        let merge_const_exp: Vec<Vec4u8> = merge_const_ref
            .iter()
            .map(|m| {
                // SAFETY: `ScalarKernel::merge_bgrx_alpha_row` initialized every slot.
                unsafe { m.assume_init() }
            })
            .collect();

        for &pl in &placements {
            // `bgra_to_subgreen_bgr3::<true>` and `::<false>`
            {
                let src = g_src0.place_pixels_from(&raw0, pl);
                let src_p = src.as_ptr();
                // SAFETY: `src` stays live inside `g_src0` for this scope.
                let bp = unsafe { BufferPointer::new(&src_p, tw) };
                let dst_bgr = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                let dst_alp = g_dst1.place_bytes_mut(tw, pl, 0xCC);
                kernel.bgra_to_subgreen_bgr3::<true>(bp, dst_bgr, dst_alp);
                assert_eq!(
                    dst_bgr,
                    bgr0_ref.as_slice(),
                    "[{tier_name}] bgra_to_subgreen<true> bgr tw={tw} {pl:?}"
                );
                assert_eq!(
                    dst_alp,
                    alp0_ref.as_slice(),
                    "[{tier_name}] bgra_to_subgreen<true> alp tw={tw} {pl:?}"
                );

                let dst_bgr_noa = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                kernel.bgra_to_subgreen_bgr3::<false>(bp, dst_bgr_noa, &mut []);
                assert_eq!(
                    dst_bgr_noa,
                    bgr0_ref.as_slice(),
                    "[{tier_name}] bgra_to_subgreen<false> tw={tw} {pl:?}"
                );
            }

            // `row_sub3_forward_and_sads`, `row_sub3_forward`, `row_sub3_inverse`,
            // `row_up_forward_and_sads_all4`, `row_up_forward`, `row_up_inverse`,
            // `row_sub3_forward_in_place`, `row_subup3_inverse`.
            {
                let cur = g_src0.place_bytes_from(&bgr0_ref, pl);
                let dst = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                assert_eq!(
                    kernel.row_sub3_forward_and_sads(cur, dst),
                    sads_r0_ref,
                    "[{tier_name}] row_sub3_forward_and_sads tw={tw} {pl:?}"
                );
                assert_eq!(dst, sub_ref.as_slice());

                let dst = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                kernel.row_sub3_forward(cur, dst);
                assert_eq!(dst, sub_ref.as_slice());

                let filt = g_src0.place_bytes_from(&sub_ref, pl);
                let dst = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                kernel.row_sub3_inverse(filt, dst);
                assert_eq!(
                    dst,
                    bgr0_ref.as_slice(),
                    "[{tier_name}] row_sub3_inverse tw={tw} {pl:?}"
                );

                let cur1 = g_src0.place_bytes_from(&bgr1_ref, pl);
                let prev0 = g_src1.place_bytes_from(&bgr0_ref, pl);
                let dst_up = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                assert_eq!(
                    kernel.row_up_forward_and_sads_all4(cur1, prev0, dst_up),
                    sads_all4_ref,
                    "[{tier_name}] row_up_forward_and_sads_all4 tw={tw} {pl:?}"
                );
                assert_eq!(dst_up, up_ref.as_slice());

                let dst_up = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                kernel.row_up_forward(cur1, prev0, dst_up);
                assert_eq!(dst_up, up_ref.as_slice());

                let up_in = g_src0.place_bytes_from(&up_ref, pl);
                let dst_inv = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                kernel.row_up_inverse(up_in, prev0, dst_inv);
                assert_eq!(dst_inv, bgr1_ref.as_slice());

                let ip_buf = g_dst0.place_bytes_mut(row_b, pl, 0);
                ip_buf.copy_from_slice(&up_ref);
                kernel.row_sub3_forward_in_place(ip_buf);
                assert_eq!(ip_buf, subup_ref.as_slice());

                let su_in = g_src0.place_bytes_from(&subup_ref, pl);
                let dst_su = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                kernel.row_subup3_inverse(su_in, prev0, dst_su);
                assert_eq!(
                    dst_su,
                    bgr1_ref.as_slice(),
                    "[{tier_name}] row_subup3_inverse tw={tw} {pl:?}"
                );
            }

            // `row_sub1_forward`, `row_sub1_inverse`, `row_up_forward`/`row_up_inverse` on 1-byte plane,
            // and `is_constant_plane`.
            {
                let a0 = g_src0.place_bytes_from(&alp0_ref, pl);
                let a1 = g_src1.place_bytes_from(&alp1_ref, pl);
                let dst = g_dst0.place_bytes_mut(tw, pl, 0xCC);
                kernel.row_sub1_forward(a0, dst);
                assert_eq!(dst, sub1_ref.as_slice());

                let sf = g_src0.place_bytes_from(&sub1_ref, pl);
                let dst = g_dst0.place_bytes_mut(tw, pl, 0xCC);
                kernel.row_sub1_inverse(sf, dst);
                assert_eq!(dst, alp0_ref.as_slice());

                let dst = g_dst0.place_bytes_mut(tw, pl, 0xCC);
                kernel.row_up_forward(a1, g_src0.place_bytes_from(&alp0_ref, pl), dst);
                assert_eq!(dst, up1_ref.as_slice());

                let uf = g_src1.place_bytes_from(&up1_ref, pl);
                let dst = g_dst0.place_bytes_mut(tw, pl, 0xCC);
                kernel.row_up_inverse(uf, g_src0.place_bytes_from(&alp0_ref, pl), dst);
                assert_eq!(dst, alp1_ref.as_slice());

                let const_plane = vec![0x5Au8; tw];
                let cp = g_src0.place_bytes_from(&const_plane, pl);
                assert_eq!(
                    kernel.is_constant_plane(cp),
                    ScalarKernel.is_constant_plane(cp)
                );
                if tw > 0 {
                    let mut diff_plane = const_plane;
                    diff_plane[tw - 1] ^= 1;
                    let dp = g_src0.place_bytes_from(&diff_plane, pl);
                    assert_eq!(
                        kernel.is_constant_plane(dp),
                        ScalarKernel.is_constant_plane(dp)
                    );
                }
            }

            // `subgreen_bgr3_to_bgra`, `row_up_subgreen_bgr3_to_bgra`, `merge_bgrx_alpha_row`,
            // `merge_bgrx_alpha_row_in_place`, `splat_row`, `copy_row_stream`.
            for do_stream in [false, true] {
                let stream = do_stream && K::STREAM_ALIGN > 1;
                let (dst_pl, slack) = stream_dst_placement(tw * 4, pl, stream);

                // `subgreen_bgr3_to_bgra` (var + const)
                {
                    let bgr = g_src0.place_bytes_from(&bgr1_ref, pl);
                    let alp = g_src1.place_bytes_from(&alp1_ref, pl);
                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: Lengths match `tw`; `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        if stream {
                            kernel.subgreen_bgr3_to_bgra::<true, false>(bgr, alp, 0, dst_u);
                        } else {
                            kernel.subgreen_bgr3_to_bgra::<false, false>(bgr, alp, 0, dst_u);
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "subgreen_bgr3_to_bgra var");
                    }
                    assert_eq!(g_dst0.view_pixels(tw, dst_pl), raw1.as_slice());

                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: Lengths match `tw`; `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        if stream {
                            kernel.subgreen_bgr3_to_bgra::<true, true>(bgr, &[], 0x7E, dst_u);
                        } else {
                            kernel.subgreen_bgr3_to_bgra::<false, true>(bgr, &[], 0x7E, dst_u);
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "subgreen_bgr3_to_bgra const");
                    }
                    for (got, exp) in g_dst0.view_pixels(tw, dst_pl).iter().zip(&raw1) {
                        assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, 0x7E));
                    }
                }

                // `row_up_subgreen_bgr3_to_bgra` (all `WRITE_DEC` x `CONST_ALPHA` combos)
                for write_dec in [false, true] {
                    let filt = g_src0.place_bytes_from(&up_ref, pl);
                    let prev = g_src1.place_bytes_from(&bgr0_ref, pl);
                    let alp = g_src2.place_bytes_from(&alp1_ref, pl);
                    let dec = g_dst1.place_bytes_mut(row_b, pl, 0x77);
                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: Lengths match `tw`/`row_b`; `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        match (stream, write_dec) {
                            (true, true) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<true, false, true>(
                                    filt, prev, dec, alp, 0, dst_u,
                                ),
                            (true, false) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<true, false, false>(
                                    filt,
                                    prev,
                                    &mut [],
                                    alp,
                                    0,
                                    dst_u,
                                ),
                            (false, true) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<false, false, true>(
                                    filt, prev, dec, alp, 0, dst_u,
                                ),
                            (false, false) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<false, false, false>(
                                    filt,
                                    prev,
                                    &mut [],
                                    alp,
                                    0,
                                    dst_u,
                                ),
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "row_up_subgreen_bgr3_to_bgra var");
                    }
                    assert_eq!(g_dst0.view_pixels(tw, dst_pl), raw1.as_slice());
                    if write_dec {
                        assert_eq!(g_dst1.view_bytes(row_b, pl), bgr1_ref.as_slice());
                    }

                    let dec = g_dst1.place_bytes_mut(row_b, pl, 0x77);
                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: Lengths match `tw`/`row_b`; `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        match (stream, write_dec) {
                            (true, true) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<true, true, true>(
                                    filt,
                                    prev,
                                    dec,
                                    &[],
                                    0x9D,
                                    dst_u,
                                ),
                            (true, false) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<true, true, false>(
                                    filt,
                                    prev,
                                    &mut [],
                                    &[],
                                    0x9D,
                                    dst_u,
                                ),
                            (false, true) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<false, true, true>(
                                    filt,
                                    prev,
                                    dec,
                                    &[],
                                    0x9D,
                                    dst_u,
                                ),
                            (false, false) => kernel
                                .row_up_subgreen_bgr3_to_bgra::<false, true, false>(
                                    filt,
                                    prev,
                                    &mut [],
                                    &[],
                                    0x9D,
                                    dst_u,
                                ),
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "row_up_subgreen_bgr3_to_bgra const");
                    }
                    for (got, exp) in g_dst0.view_pixels(tw, dst_pl).iter().zip(&raw1) {
                        assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, 0x9D));
                    }
                    if write_dec {
                        assert_eq!(g_dst1.view_bytes(row_b, pl), bgr1_ref.as_slice());
                    }
                }

                // `merge_bgrx_alpha_row`
                {
                    let src = g_src0.place_pixels_from(&raw0, pl);
                    let alp = g_src1.place_bytes_from(&alpha_in, pl);
                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: Lengths match `tw`; `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        if stream {
                            kernel.merge_bgrx_alpha_row::<true, false>(src, alp, 0, dst_u);
                        } else {
                            kernel.merge_bgrx_alpha_row::<false, false>(src, alp, 0, dst_u);
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "merge_bgrx_alpha_row var");
                    }
                    assert_eq!(g_dst0.view_pixels(tw, dst_pl), merge_var_exp.as_slice());

                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: Lengths match `tw`; `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        if stream {
                            kernel.merge_bgrx_alpha_row::<true, true>(src, &[], 0xC3, dst_u);
                        } else {
                            kernel.merge_bgrx_alpha_row::<false, true>(src, &[], 0xC3, dst_u);
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "merge_bgrx_alpha_row const");
                    }
                    assert_eq!(g_dst0.view_pixels(tw, dst_pl), merge_const_exp.as_slice());
                }

                // `splat_row`
                {
                    let px = Vec4u8(0x11, 0x22, 0x33, 0x44);
                    let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                    // SAFETY: `stream_dst_placement` ensures 64-byte alignment when `stream`.
                    unsafe {
                        if stream {
                            kernel.splat_row::<true>(dst_u, px);
                        } else {
                            kernel.splat_row::<false>(dst_u, px);
                        }
                    }
                    kernel.fence_stream();
                    if slack > 0 {
                        g_dst0.check_end_slack(slack, "splat_row");
                    }
                    assert!(g_dst0.view_pixels(tw, dst_pl).iter().all(|&p| p == px));
                }
            }

            // `merge_bgrx_alpha_row_in_place`
            {
                let alp = g_src1.place_bytes_from(&alpha_in, pl);
                let px_buf = g_dst0.place_pixels_mut_from(&raw0, pl);
                kernel.merge_bgrx_alpha_row_in_place::<false>(px_buf, alp, 0);
                assert_eq!(px_buf, merge_var_exp.as_slice());

                let px_buf = g_dst0.place_pixels_mut_from(&raw0, pl);
                kernel.merge_bgrx_alpha_row_in_place::<true>(px_buf, &[], 0xC3);
                assert_eq!(px_buf, merge_const_exp.as_slice());
            }

            // `copy_row_stream` (`tw` multiple of 16 -> exact 64-byte aligned FlushEnd & FlushStart)
            if tw.is_multiple_of(16) {
                let src = g_src0.place_pixels_from(&raw0, pl);
                let dst_u = g_dst0.place_pixels_uninit(tw, pl);
                // SAFETY: `src.len() == dst_u.len() == tw`, `tw % 16 == 0`, and
                // `pl` is page-aligned (`FlushStart`) or `page_aligned - tw*4` (`FlushEnd`),
                // both 64-byte aligned.
                unsafe {
                    kernel.copy_row_stream(src, dst_u);
                }
                kernel.fence_stream();
                assert_eq!(g_dst0.view_pixels(tw, pl), raw0.as_slice());
            }

            // `diff_and_update_row::<false>` and `::<true>` (clean + dirty)
            {
                let src = g_src0.place_pixels_from(&raw0, pl);
                let src_p = src.as_ptr();
                // SAFETY: `src` lives in `g_src0` for this scope.
                let bp = unsafe { BufferPointer::new(&src_p, tw) };
                let sh_clean = g_dst0.place_pixels_mut_from(&raw0, pl);
                assert_eq!(kernel.diff_and_update_row::<false>(bp, sh_clean), None);
                assert_eq!(kernel.diff_and_update_row::<true>(bp, sh_clean), None);

                let src1 = g_src0.place_pixels_from(&raw1, pl);
                let src1_p = src1.as_ptr();
                // SAFETY: `src1` lives in `g_src0` for this scope.
                let bp1 = unsafe { BufferPointer::new(&src1_p, tw) };
                let mut sh_ref = raw0.clone();
                let exp_x = ScalarKernel.diff_and_update_row::<false>(bp1, &mut sh_ref);
                let sh_k = g_dst0.place_pixels_mut_from(&raw0, pl);
                assert_eq!(kernel.diff_and_update_row::<false>(bp1, sh_k), exp_x);
                assert_eq!(sh_k, sh_ref.as_slice());

                let mut sh_ref_a = raw0.clone();
                let exp_a = ScalarKernel.diff_and_update_row::<true>(bp1, &mut sh_ref_a);
                let sh_ka = g_dst0.place_pixels_mut_from(&raw0, pl);
                assert_eq!(kernel.diff_and_update_row::<true>(bp1, sh_ka), exp_a);
                assert_eq!(sh_ka, sh_ref_a.as_slice());
            }

            // `copy_and_scan_row::<false>` and `::<true>`
            {
                let raw_bytes = bytemuck::cast_slice::<Vec4u8, u8>(&raw0);
                let first_w = raw0
                    .first()
                    .map_or(0xFF00_0000, |p| u32::from_ne_bytes([p.0, p.1, p.2, 0xFF]));
                let src = g_src0.place_bytes_from(raw_bytes, pl);
                let dst = g_dst0.place_bytes_mut(tw * 4, pl, 0xCC);
                let mut ref_dst = vec![0u8; tw * 4];
                // SAFETY: `src` is readable and `dst`/`ref_dst` are writable for `tw * 4` bytes.
                let (exp_x, got_x) = unsafe {
                    (
                        ScalarKernel.copy_and_scan_row::<false>(
                            src.as_ptr(),
                            ref_dst.as_mut_ptr(),
                            tw,
                            first_w,
                        ),
                        kernel.copy_and_scan_row::<false>(
                            src.as_ptr(),
                            dst.as_mut_ptr(),
                            tw,
                            first_w,
                        ),
                    )
                };
                assert_eq!(got_x, exp_x);
                assert_eq!(dst, ref_dst.as_slice());

                let dst_a = g_dst0.place_bytes_mut(tw * 4, pl, 0xCC);
                // SAFETY: `src` is readable and `dst_a`/`ref_dst` are writable for `tw * 4` bytes.
                let (exp_a, got_a) = unsafe {
                    (
                        ScalarKernel.copy_and_scan_row::<true>(
                            src.as_ptr(),
                            ref_dst.as_mut_ptr(),
                            tw,
                            first_w,
                        ),
                        kernel.copy_and_scan_row::<true>(
                            src.as_ptr(),
                            dst_a.as_mut_ptr(),
                            tw,
                            first_w,
                        ),
                    )
                };
                assert_eq!(got_a, exp_a);
                assert_eq!(dst_a, ref_dst.as_slice());
            }

            // `scan_bimodal_row` (`tw >= 2`)
            if tw >= 2 {
                let src = g_src0.place_pixels_from(&raw0, pl);
                // SAFETY: `src` has `tw >= 2` initialized pixels.
                let (exp, got) = unsafe {
                    (
                        ScalarKernel.scan_bimodal_row(src.as_ptr(), tw),
                        kernel.scan_bimodal_row(src.as_ptr(), tw),
                    )
                };
                assert_eq!(got, exp, "[{tier_name}] scan_bimodal_row tw={tw} {pl:?}");
            }

            // `misra_gries_pass1` (`tw >= 1`, `th = 1` and `th = 3`)
            if tw >= 1 {
                for th in [1usize, 3] {
                    let pixels = fill_pattern_pixels(tw * th, 7 + th);
                    let src = g_src0.place_pixels_from(&pixels, pl);
                    let sp = src.as_ptr();
                    // SAFETY: `src` lives in `g_src0` for this scope.
                    let bp = unsafe { BufferPointer::new(&sp, tw * th) };
                    let img = ImagePointer::new(bp, tw, th, tw);
                    let suffix = palette::MgSuffix {
                        img,
                        rect: TileRect {
                            x: 0,
                            y: 0,
                            w: tw as u32,
                            h: th as u32,
                        },
                        ovf_ry: 0,
                        ovf_x: 0,
                        pf_rows: false,
                    };
                    let mut st = palette::MgState::default();
                    let thresh = (tw * th * 35).div_ceil(100);
                    // SAFETY: `suffix.rect` matches `img` (`tw * th` pixels), and
                    // `tier_name` comes from `Tier::supported_tiers()`.
                    #[cfg(target_arch = "x86_64")]
                    let early = if matches!(tier_name, "avx2" | "avx512") {
                        unsafe { palette::mg_avx2::pass1(suffix, thresh, &mut st) }
                    } else {
                        unsafe { palette::mg_pass1_scalar(suffix, thresh, &mut st) }
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let early = unsafe { palette::mg_pass1_scalar(suffix, thresh, &mut st) };
                    if !early {
                        let n = tw * th;
                        assert!(st.n0 + st.n1 <= n && (n - st.n0 - st.n1).is_multiple_of(3));
                    }
                }
            }
        }
    }

    // 2. Arbitrary non-multiple-of-3 byte lengths `0..=200` for `row_sub3_inverse`.
    for len in 0..=200usize {
        let src_data = fill_pattern_bytes(len, 11);
        let mut ref_out = vec![0u8; len];
        ScalarKernel.row_sub3_inverse(&src_data, &mut ref_out);
        for &pl in &placements {
            let src = g_src0.place_bytes_from(&src_data, pl);
            let dst = g_dst0.place_bytes_mut(len, pl, 0xCC);
            kernel.row_sub3_inverse(src, dst);
            assert_eq!(
                dst,
                ref_out.as_slice(),
                "[{tier_name}] row_sub3_inverse len={len} {pl:?}"
            );
        }
    }

    // 3. `validate_palette_indices`, `pack_palette_indices`, and
    //    `decode_palette_{1,2,4,8}bpp_row` across widths `0..=130` with exact
    //    minimum packed slices flush against `PROT_NONE`.
    let mut pal256 = Vec::with_capacity(256 * 4);
    let mut lut8 = [0u32; MAX_PALETTE_COLORS];
    for (i, slot) in lut8.iter_mut().enumerate() {
        let px = [
            (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8,
            (i.wrapping_mul(73).wrapping_add(29) & 0xFF) as u8,
            (i.wrapping_mul(113).wrapping_add(53) & 0xFF) as u8,
            if i.is_multiple_of(2) { 0xFF } else { 0x80 },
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

    for tw in 0..=130usize {
        for n_colors in [2usize, 3, 4, 5, 15, 16, 17, 255, 256] {
            let valid_byte: u8 = if n_colors <= 2 {
                0xAA
            } else if n_colors == 3 {
                0b10_01_00_10
            } else if n_colors <= 4 {
                0xFF
            } else if n_colors <= 16 {
                (((n_colors - 1) as u8) << 4) | (((n_colors - 2) as u8) & 0x0F)
            } else {
                (n_colors - 1) as u8
            };
            let mut val_data = vec![valid_byte; tw];
            for &pl in &placements {
                let s = g_src0.place_bytes_from(&val_data, pl);
                assert_eq!(
                    kernel.validate_palette_indices(n_colors, s),
                    ScalarKernel.validate_palette_indices(n_colors, s),
                    "[{tier_name}] validate_palette_indices valid n={n_colors} len={tw} {pl:?}"
                );
            }
            if tw > 0
                && (n_colors == 3 || (5..16).contains(&n_colors) || (17..256).contains(&n_colors))
            {
                val_data[tw - 1] = 0xFF;
                for &pl in &placements {
                    let s = g_src0.place_bytes_from(&val_data, pl);
                    assert_eq!(
                        kernel.validate_palette_indices(n_colors, s),
                        ScalarKernel.validate_palette_indices(n_colors, s),
                        "[{tier_name}] validate_palette_indices bad n={n_colors} len={tw} {pl:?}"
                    );
                }
            }
        }

        for n_colors in [1usize, 2, 3, 4, 5, 16, 17, 256] {
            let indices: Vec<u8> = (0..tw)
                .map(|i| ((i.wrapping_mul(19).wrapping_add(tw * 7 + n_colors)) % n_colors) as u8)
                .collect();
            let packed_len = packed_palette_indices_len(tw, n_colors);
            let mut packed_ref = vec![0x5Au8; packed_len];
            let ref_n = ScalarKernel.pack_palette_indices(&indices, n_colors, &mut packed_ref);
            for &pl in &placements {
                let idx_g = g_src0.place_bytes_from(&indices, pl);
                let out_g = g_dst0.place_bytes_mut(packed_len, pl, 0xCC);
                let got_n = kernel.pack_palette_indices(idx_g, n_colors, out_g);
                assert_eq!(got_n, ref_n);
                assert_eq!(out_g, packed_ref.as_slice());
            }

            if n_colors <= 1 {
                continue;
            }
            let idx_offsets: &[usize] = match n_colors {
                2 => &[0, 1, 7],
                3 | 4 => &[0, 1, 3],
                5..=16 => &[0, 1],
                _ => &[0],
            };
            for &idx_pos in idx_offsets {
                let total_px = tw + idx_pos;
                let full_idx: Vec<u8> = (0..total_px)
                    .map(|i| ((i.wrapping_mul(23).wrapping_add(n_colors)) % n_colors) as u8)
                    .collect();
                let min_packed_len = packed_palette_indices_len(total_px, n_colors);
                let mut packed = vec![0u8; min_packed_len];
                ScalarKernel.pack_palette_indices(&full_idx, n_colors, &mut packed);

                let mut exp_u = vec![MaybeUninit::uninit(); tw];
                // SAFETY: `packed` holds `total_px == idx_pos + tw` packed pixels.
                unsafe {
                    if n_colors <= 2 {
                        ScalarKernel
                            .decode_palette_1bpp_row::<false>(c0, c1, &packed, idx_pos, &mut exp_u);
                    } else if n_colors <= 4 {
                        ScalarKernel
                            .decode_palette_2bpp_row::<false>(&lut2, &packed, idx_pos, &mut exp_u);
                    } else if n_colors <= 16 {
                        ScalarKernel
                            .decode_palette_4bpp_row::<false>(&lut4, &packed, idx_pos, &mut exp_u);
                    } else {
                        ScalarKernel.decode_palette_8bpp_row::<false>(&lut8, &packed, &mut exp_u);
                    }
                }
                let exp: Vec<Vec4u8> = exp_u
                    .iter()
                    .map(|m| {
                        // SAFETY: `ScalarKernel::decode_palette_*bpp_row` initialized every slot.
                        unsafe { m.assume_init() }
                    })
                    .collect();

                let can_stream =
                    K::STREAM_ALIGN > 1 && tw.is_multiple_of(16) && idx_pos.is_multiple_of(8);
                let stream_modes: &[bool] = if can_stream { &[false, true] } else { &[false] };
                for &stream in stream_modes {
                    for &pl in &placements {
                        let p_src = g_src0.place_bytes_from(&packed, pl);
                        let dst_u = g_dst0.place_pixels_uninit(tw, pl);
                        // SAFETY: `p_src` has exact minimum packed byte length; when `stream` is
                        // `true`, `tw % 16 == 0` so `FlushEnd`/`FlushStart` are both 64-byte aligned.
                        unsafe {
                            if n_colors <= 2 {
                                if stream {
                                    kernel.decode_palette_1bpp_row::<true>(
                                        c0, c1, p_src, idx_pos, dst_u,
                                    );
                                } else {
                                    kernel.decode_palette_1bpp_row::<false>(
                                        c0, c1, p_src, idx_pos, dst_u,
                                    );
                                }
                            } else if n_colors <= 4 {
                                if stream {
                                    kernel.decode_palette_2bpp_row::<true>(
                                        &lut2, p_src, idx_pos, dst_u,
                                    );
                                } else {
                                    kernel.decode_palette_2bpp_row::<false>(
                                        &lut2, p_src, idx_pos, dst_u,
                                    );
                                }
                            } else if n_colors <= 16 {
                                if stream {
                                    kernel.decode_palette_4bpp_row::<true>(
                                        &lut4, p_src, idx_pos, dst_u,
                                    );
                                } else {
                                    kernel.decode_palette_4bpp_row::<false>(
                                        &lut4, p_src, idx_pos, dst_u,
                                    );
                                }
                            } else if stream {
                                kernel.decode_palette_8bpp_row::<true>(&lut8, p_src, dst_u);
                            } else {
                                kernel.decode_palette_8bpp_row::<false>(&lut8, p_src, dst_u);
                            }
                        }
                        if stream {
                            kernel.fence_stream();
                        }
                        assert_eq!(
                            g_dst0.view_pixels(tw, pl),
                            exp.as_slice(),
                            "[{tier_name}] decode_palette n={n_colors} tw={tw} idx={idx_pos} stream={stream} {pl:?}"
                        );
                    }
                }
            }
        }
    }

    // 4. `probe_strip_*` and `score_strip_row`: exact 64 B flush-end, flush-start,
    //    and all 64-byte-relative alignments `0..=64`.
    let strip_a: [Vec4u8; 16] = std::array::from_fn(|i| {
        Vec4u8(
            (i * 17 + 3) as u8,
            (i * 31 + 19) as u8,
            (i * 43 + 7) as u8,
            (0x80 + i * 5) as u8,
        )
    });
    let mut strip_b = strip_a;
    strip_b[15].1 ^= 0x40;
    let mut strip_c = strip_a;
    strip_c[0].2 ^= 0x20;
    let strip_placements: Vec<Placement> = placements
        .into_iter()
        .chain((0..=64usize).map(Placement::StartOffset))
        .chain((1..=64usize).map(Placement::EndWithSlack))
        .collect();
    for &pl in &strip_placements {
        let ca = g_src0.place_pixels_from(&strip_a, pl);
        let pb = g_src1.place_pixels_from(&strip_b, pl);
        let pc = g_src2.place_pixels_from(&strip_c, pl);
        // SAFETY: Each slice contains exactly 16 initialized `Vec4u8` pixels.
        unsafe {
            assert_eq!(
                kernel.probe_strip_activity::<false>(ca.as_ptr(), pb.as_ptr()),
                ScalarKernel.probe_strip_activity::<false>(ca.as_ptr(), pb.as_ptr())
            );
            assert_eq!(
                kernel.probe_strip_activity::<true>(ca.as_ptr(), pb.as_ptr()),
                ScalarKernel.probe_strip_activity::<true>(ca.as_ptr(), pb.as_ptr())
            );
            assert_eq!(
                kernel.probe_curr_strip_hash::<false>(ca.as_ptr(), pb.as_ptr()),
                ScalarKernel.probe_curr_strip_hash::<false>(ca.as_ptr(), pb.as_ptr())
            );
            assert_eq!(
                kernel.probe_curr_strip_hash::<true>(ca.as_ptr(), pb.as_ptr()),
                ScalarKernel.probe_curr_strip_hash::<true>(ca.as_ptr(), pb.as_ptr())
            );
            assert_eq!(
                kernel.hash_prev_strip_non_uniform::<false>(ca.as_ptr()),
                ScalarKernel.hash_prev_strip_non_uniform::<false>(ca.as_ptr())
            );
            assert_eq!(
                kernel.hash_prev_strip_non_uniform::<true>(ca.as_ptr()),
                ScalarKernel.hash_prev_strip_non_uniform::<true>(ca.as_ptr())
            );
            assert_eq!(
                kernel.score_strip_row::<false>(ca.as_ptr(), pb.as_ptr(), pc.as_ptr()),
                ScalarKernel.score_strip_row::<false>(ca.as_ptr(), pb.as_ptr(), pc.as_ptr())
            );
            assert_eq!(
                kernel.score_strip_row::<true>(ca.as_ptr(), pb.as_ptr(), pc.as_ptr()),
                ScalarKernel.score_strip_row::<true>(ca.as_ptr(), pb.as_ptr(), pc.as_ptr())
            );
        }
    }

    // 5. `copy_bytes_stream`: flush-end & flush-start across `0..=130` + `255..=300`,
    //    plus exhaustive `0..=64` alignment sweep against both guard pages.
    let stream_lens: Vec<usize> = (0..=130usize).chain([255, 256, 257, 300]).collect();
    for &len in &stream_lens {
        let data = fill_pattern_bytes(len, 19);
        for &pl in &placements {
            let src = g_src0.place_bytes_from(&data, pl);
            let dst = g_dst0.place_bytes_mut(len, pl, 0xCC);
            // SAFETY: Disjoint guard buffers; `src` readable and `dst` writable for `len` bytes.
            unsafe {
                kernel.copy_bytes_stream(src.as_ptr(), dst.as_mut_ptr(), len);
            }
            kernel.fence_stream();
            assert_eq!(
                dst,
                data.as_slice(),
                "[{tier_name}] copy_bytes_stream len={len} {pl:?}"
            );
        }
    }
    for align in 0..=64usize {
        for &len in &[
            0usize, 1, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 256, 300,
        ] {
            let data = fill_pattern_bytes(len, 23 + align);
            let src = g_src0.place_bytes_from(&data, Placement::FlushEnd);
            let dst = g_dst0.place_bytes_mut(len, Placement::StartOffset(align), 0xCC);
            // SAFETY: Disjoint guard buffers; exact bounds verified by `place_bytes_*`.
            unsafe {
                kernel.copy_bytes_stream(src.as_ptr(), dst.as_mut_ptr(), len);
            }
            kernel.fence_stream();
            assert_eq!(dst, data.as_slice());

            let src2 = g_src0.place_bytes_from(&data, Placement::StartOffset(align));
            let dst2 = g_dst0.place_bytes_mut(len, Placement::EndWithSlack(align), 0xCC);
            // SAFETY: Disjoint guard buffers; exact bounds verified by `place_bytes_*`.
            unsafe {
                kernel.copy_bytes_stream(src2.as_ptr(), dst2.as_mut_ptr(), len);
            }
            kernel.fence_stream();
            g_dst0.check_end_slack(align, "copy_bytes_stream end slack");
            assert_eq!(
                g_dst0.view_bytes(len, Placement::EndWithSlack(align)),
                data.as_slice()
            );
        }
    }

    // 6. `screen_and_diff_row_band_2d`: full 128-px quadrant + clipped 13-px edge,
    //    flush-end and flush-start on both `src` and `shadow`.
    let band_w = SUBTILE_W + 13;
    let band_h = 2usize;
    let band_stride = band_w * 4;
    let band_bytes = band_h * band_stride;
    let base_band = fill_pattern_bytes(band_bytes, 31);
    let mut dirty_band = base_band.clone();
    dirty_band[band_stride + (SUBTILE_W + 5) * 4] ^= 0x55;
    let key = tile_hash::TileHashKey::from_seed(0x6A0D_9A6E_1234_5678);
    for has_alpha in [false, true] {
        let mut init_h = [[0u8; 16]; 2];
        for (qx, slot) in init_h.iter_mut().enumerate() {
            let x0 = qx * SUBTILE_W;
            let cw = (band_w - x0).min(SUBTILE_W);
            let qrect = TileRect {
                x: x0 as u32,
                y: 0,
                w: cw as u32,
                h: band_h as u32,
            };
            // SAFETY: `qrect` lies strictly inside `base_band`.
            *slot = unsafe {
                if has_alpha {
                    tile_hash::hash_rect_from_shadow::<true>(
                        &key,
                        base_band.as_ptr(),
                        band_stride,
                        qrect,
                    )
                    .hash
                } else {
                    tile_hash::hash_rect_from_shadow::<false>(
                        &key,
                        base_band.as_ptr(),
                        band_stride,
                        qrect,
                    )
                    .hash
                }
            };
        }
        for &pl in &placements {
            let src = g_src0.place_bytes_from(&dirty_band, pl);
            let sh = g_dst0.place_bytes_mut(band_bytes, pl, 0);
            sh.copy_from_slice(&base_band);
            let slots = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            let scans = SlotScans::new(2, key);
            let mut prev_h = init_h;
            let sp = src.as_ptr();
            // SAFETY: `src` stays live inside `g_src0` for this scope.
            let bp = unsafe { BufferPointer::new(&sp, band_bytes) };
            // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1.
            let aos = unsafe { bp.cast::<Vec4u8>() };
            let src_img = ImagePointer::new(aos, band_w, band_h, band_w);
            let sh_rows = DisjointImageMut::from_slice(sh, band_stride);
            let ctx = ActiveRowBandCtx {
                data: bp,
                src: src_img,
                shadow: sh_rows,
                stride: band_stride,
                y0: 0,
                y1: band_h,
                slot_base: 0,
                dirty_slots: &slots,
                slot_scans: Some(&scans),
                cache_non_empty: true,
            };
            // SAFETY: `sh` covers `band_h` rows exclusively owned by this test.
            let ok = unsafe {
                if has_alpha {
                    kernel.screen_and_diff_row_band_2d::<true>(&ctx, &scans, &mut prev_h)
                } else {
                    kernel.screen_and_diff_row_band_2d::<false>(&ctx, &scans, &mut prev_h)
                }
            };
            assert!(ok);
            assert_eq!(
                SlotDirty::decode(slots[0].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_ne!(
                SlotDirty::decode(slots[1].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_eq!(sh, dirty_band.as_slice());
        }
    }
}

#[test]
fn test_simd_kernels_guard_page_bounds() {
    struct RunGuardPages(&'static str);

    impl WithRowKernel for RunGuardPages {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            verify_kernel_guard_pages(kernel, self.0);
        }
    }

    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());
    for &tier in &tiers {
        tier.dispatch(RunGuardPages(tier.label()));
    }
}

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

//! Hardware `mmap` `PROT_NONE` guard-page bounds tests for [`ScalarKernel`],
//! every host-supported SIMD [`RowKernel`] operation, parallel scroll blits,
//! palette tile decode, `BandRepRow`, `StripRans`, and pure-Rust JPEG decode.
//!
//! Places source and destination buffers flush against both trailing and leading
//! `PROT_NONE` pages (`PROT_NONE | RW | PROT_NONE`) so any 1-byte over-read,
//! under-read, over-write, or under-write faults immediately with `SIGSEGV`.

use std::mem::MaybeUninit;
#[cfg(any(
    feature = "decode",
    all(feature = "encode", feature = "jpeg", feature = "pure-rust-decode")
))]
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use super::SENTINEL_BYTE;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::BandRepRowKernel;
use crate::filtering::PaletteKernel;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::arch;
use crate::filtering::arch::WithRowKernel;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::filtering::band_reprow::filter_band_reprow_leaf_with;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::filtering::band_reprow::unfilter_band_reprow_leaf_with_dict;
use crate::filtering::palette;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_tile;
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::SlotDirty;
#[cfg(feature = "decode")]
use crate::filtering::scroll::SlotCopyRegion;
#[cfg(feature = "decode")]
use crate::filtering::scroll::apply_copy_rect_in_place;
#[cfg(feature = "decode")]
use crate::filtering::scroll::apply_copy_rect_in_place_parallel;
#[cfg(feature = "decode")]
use crate::filtering::scroll::apply_copy_rect_in_place_parallel_with;
#[cfg(feature = "decode")]
use crate::filtering::scroll::copy_frame_region_parallel;
use crate::filtering::strip_rans::BANDS;
use crate::filtering::strip_rans::N_GROUPS;
use crate::filtering::strip_rans::StripRansDecScratch;
use crate::filtering::strip_rans::StripRansEncScratch;
use crate::filtering::strip_rans::encode_strip_rans_data_with;
use crate::filtering::strip_rans::parse_strip_rans_wire;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::filtering::strip_rans::unfilter_strip_rans_leaf;
use crate::filtering::tile_cache::SlotScans;
use crate::filtering::tile_hash;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::AlphaChannel;
#[cfg(feature = "decode")]
use crate::format::CopyRect;
#[cfg(feature = "pure-rust-decode")]
use crate::format::JpegQuality;
#[cfg(all(feature = "encode", feature = "jpeg", feature = "pure-rust-decode"))]
use crate::format::JpegSubsamp;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::LeafPayload;
use crate::format::SUBTILE_W;
use crate::format::TileRect;
use crate::format::packed_palette_indices_len;
#[cfg(feature = "pure-rust-decode")]
use crate::pure_rust_decode::PureRustJpegDecompressor;
#[cfg(all(feature = "encode", feature = "jpeg", feature = "pure-rust-decode"))]
use crate::sharding_compression::JpegQuantMode;
#[cfg(any(
    all(feature = "encode", feature = "decode"),
    all(feature = "encode", feature = "jpeg", feature = "pure-rust-decode")
))]
use crate::sharding_compression::ShardingCompressor;
#[cfg(feature = "decode")]
use crate::sharding_compression::ShardingDecompressor;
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

    /// Copies `src` bytes into a mutable guard-page slice according to `placement`.
    #[cfg(feature = "decode")]
    fn place_bytes_mut_from(&mut self, src: &[u8], placement: Placement) -> &mut [u8] {
        let off = self.offset_for(src.len(), placement);
        let rw = self.rw_slice_mut();
        if let Placement::EndWithSlack(slack) = placement {
            rw[off + src.len()..off + src.len() + slack].fill(SENTINEL_BYTE);
        }
        let s = &mut rw[off..off + src.len()];
        s.copy_from_slice(src);
        s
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
            // SAFETY: `raw1` stays live for this scope.
            let bp1 = unsafe { BufferPointer::new(&p1, tw) };
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_ref, &mut alp0_ref);
            ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_ref, &mut alp1_ref);
        }

        let mut sub_ref = vec![0u8; row_b];
        let costs_r0_ref = ScalarKernel.row_sub3_forward_and_costs(&bgr0_ref, &mut sub_ref);
        let mut up_ref = vec![0u8; row_b];
        let costs_all4_ref =
            ScalarKernel.row_up_forward_and_costs_all4(&bgr1_ref, &bgr0_ref, &mut up_ref);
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

            // `row_sub3_forward_and_costs`, `row_sub3_forward`, `row_sub3_inverse`,
            // `row_up_forward_and_costs_all4`, `row_up_forward`, `row_up_inverse`,
            // `row_sub3_forward_in_place`, `row_subup3_inverse`.
            {
                let cur = g_src0.place_bytes_from(&bgr0_ref, pl);
                let dst = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
                assert_eq!(
                    kernel.row_sub3_forward_and_costs(cur, dst),
                    costs_r0_ref,
                    "[{tier_name}] row_sub3_forward_and_costs tw={tw} {pl:?}"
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
                    kernel.row_up_forward_and_costs_all4(cur1, prev0, dst_up),
                    costs_all4_ref,
                    "[{tier_name}] row_up_forward_and_costs_all4 tw={tw} {pl:?}"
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
            // `splat_row`.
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

            // `scan_bimodal_row` (`tw >= 2`), `has_chroma_bleed_2x2_row_pair`,
            // and `scan_guillotine_strip_row` (`2 <= tw <= SUBTILE_W`).
            {
                let r0 = g_src0.place_pixels_from(&raw0, pl);
                let r1 = g_src1.place_pixels_from(&raw1, pl);
                // SAFETY: `r0` and `r1` each contain `tw` initialized `Vec4u8` pixels.
                let (exp_bleed, got_bleed) = unsafe {
                    (
                        ScalarKernel.has_chroma_bleed_2x2_row_pair(r0.as_ptr(), r1.as_ptr(), tw),
                        kernel.has_chroma_bleed_2x2_row_pair(r0.as_ptr(), r1.as_ptr(), tw),
                    )
                };
                assert_eq!(
                    got_bleed, exp_bleed,
                    "[{tier_name}] has_chroma_bleed_2x2_row_pair tw={tw} {pl:?}"
                );

                if tw >= 2 {
                    let r0_ptr = r0.as_ptr();
                    // SAFETY: `r0` stays live inside `g_src0` for this scope.
                    let bp = unsafe { BufferPointer::new(&r0_ptr, tw) };
                    assert_eq!(
                        kernel.scan_bimodal_row(bp),
                        ScalarKernel.scan_bimodal_row(bp),
                        "[{tier_name}] scan_bimodal_row tw={tw} {pl:?}"
                    );
                }

                if (2..=SUBTILE_W).contains(&tw) {
                    for shift in [3u32, 4u32] {
                        let (mut sx_sm_s, mut sx_mid_s, mut sx_sh_s) =
                            ([0u16; 16], [0u16; 16], [0u16; 16]);
                        let (mut sx_sm_k, mut sx_mid_k, mut sx_sh_k) =
                            ([0u16; 16], [0u16; 16], [0u16; 16]);
                        // SAFETY: `r0` has `tw` initialized pixels (`2 <= tw <= SUBTILE_W`) and `shift` is 3 or 4.
                        let (exp_g, got_g) = unsafe {
                            (
                                ScalarKernel.scan_guillotine_strip_row(
                                    r0.as_ptr(),
                                    tw,
                                    shift,
                                    &mut sx_sm_s,
                                    &mut sx_mid_s,
                                    &mut sx_sh_s,
                                ),
                                kernel.scan_guillotine_strip_row(
                                    r0.as_ptr(),
                                    tw,
                                    shift,
                                    &mut sx_sm_k,
                                    &mut sx_mid_k,
                                    &mut sx_sh_k,
                                ),
                            )
                        };
                        assert_eq!(
                            (got_g, sx_sm_k, sx_mid_k, sx_sh_k),
                            (exp_g, sx_sm_s, sx_mid_s, sx_sh_s),
                            "[{tier_name}] scan_guillotine_strip_row tw={tw} shift={shift} {pl:?}"
                        );
                    }
                }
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
                    #[cfg(target_arch = "x86_64")]
                    let early = if matches!(tier_name, "avx2" | "avx512") {
                        // SAFETY: `suffix.rect` matches `img`, and `tier_name` comes from
                        // `Tier::supported_tiers()` which verified AVX2 support.
                        unsafe { palette::mg_avx2::pass1(suffix, thresh, &mut st) }
                    } else {
                        // SAFETY: `suffix.rect` matches `img`.
                        unsafe { palette::mg_pass1_scalar(suffix, thresh, &mut st) }
                    };
                    #[cfg(all(
                        target_arch = "aarch64",
                        target_feature = "neon",
                        target_endian = "little"
                    ))]
                    let early = if tier_name == "neon" {
                        // SAFETY: `suffix.rect` matches `img`, and NEON is enabled at compile time.
                        unsafe { palette::mg_neon::pass1(suffix, thresh, &mut st) }
                    } else {
                        // SAFETY: `suffix.rect` matches `img`.
                        unsafe { palette::mg_pass1_scalar(suffix, thresh, &mut st) }
                    };
                    #[cfg(not(any(
                        target_arch = "x86_64",
                        all(
                            target_arch = "aarch64",
                            target_feature = "neon",
                            target_endian = "little"
                        )
                    )))]
                    // SAFETY: `suffix.rect` matches `img`.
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
            let aos = bp.cast::<Vec4u8>();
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
                thin_hshift: None,
            };
            let mut band_scratch = tile_hash::BandHasherScratch::default();
            // SAFETY: `sh` covers `band_h` rows exclusively owned by this test.
            let ok = unsafe {
                if has_alpha {
                    kernel.screen_and_diff_row_band_2d::<true>(
                        &ctx,
                        &scans,
                        &mut prev_h,
                        &mut band_scratch,
                    )
                } else {
                    kernel.screen_and_diff_row_band_2d::<false>(
                        &ctx,
                        &scans,
                        &mut prev_h,
                        &mut band_scratch,
                    )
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

fn verify_decode_palette_tile_guard_pages<K: RowKernel>(kernel: K, tier_name: &str) {
    let mut g_pal = GuardPageBuf::new(4096);
    let mut g_packed = GuardPageBuf::new(4096);
    let mut g_dst = GuardPageBuf::new(64 * 1024);
    let placements = [Placement::FlushEnd, Placement::FlushStart];

    for &(tw, th, stride_pad) in &[
        (1usize, 3, 0),
        (15, 4, 3),
        (16, 4, 0),
        (64, 3, 0),
        (65, 3, 5),
    ] {
        let stride_px = tw + stride_pad;
        let n_px = tw * th;
        for &n_colors in &[2usize, 3, 4, 5, 16, 17, 256] {
            let indices: Vec<u8> = (0..n_px)
                .map(|i| ((i.wrapping_mul(29).wrapping_add(tw * 3 + n_colors)) % n_colors) as u8)
                .collect();
            let packed_len = packed_palette_indices_len(n_px, n_colors);
            let mut packed_vec = vec![0u8; packed_len];
            ScalarKernel.pack_palette_indices(&indices, n_colors, &mut packed_vec);

            for pal_has_alpha in [false, true] {
                let entry_bytes = if pal_has_alpha { 4 } else { 3 };
                let mut pal_vec = Vec::with_capacity(n_colors * entry_bytes);
                let mut lut = Vec::with_capacity(n_colors);
                for i in 0..n_colors {
                    let b = (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8;
                    let g = (i.wrapping_mul(73).wrapping_add(29) & 0xFF) as u8;
                    let r = (i.wrapping_mul(113).wrapping_add(53) & 0xFF) as u8;
                    let a = if pal_has_alpha {
                        ((i * 19 + 7) & 0xFF) as u8
                    } else {
                        0xFF
                    };
                    pal_vec.push(b);
                    pal_vec.push(g);
                    pal_vec.push(r);
                    if pal_has_alpha {
                        pal_vec.push(a);
                    }
                    lut.push(Vec4u8(b, g, r, a));
                }

                for allow_stream in [false, true] {
                    for &pl in &placements {
                        let pal_g = g_pal.place_bytes_from(&pal_vec, pl);
                        let packed_g = g_packed.place_bytes_from(&packed_vec, pl);
                        let canvas_px = th * stride_px;
                        let dst_u = g_dst.place_pixels_uninit(canvas_px, pl);
                        let view = TileViewMut::from_slice(dst_u, tw, th, stride_px);
                        let streamed = decode_palette_tile(
                            kernel,
                            pal_has_alpha,
                            pal_g,
                            n_colors,
                            packed_g,
                            view,
                            allow_stream,
                        )
                        .unwrap();
                        if streamed {
                            kernel.fence_stream();
                        }
                        let got = g_dst.view_pixels(canvas_px, pl);
                        for ry in 0..th {
                            for rx in 0..tw {
                                let exp = lut[usize::from(indices[ry * tw + rx])];
                                assert_eq!(
                                    got[ry * stride_px + rx],
                                    exp,
                                    "[{tier_name}] decode_palette_tile {tw}x{th} pad={stride_pad} n={n_colors} alpha={pal_has_alpha} stream={allow_stream} {pl:?}"
                                );
                            }
                            for rx in tw..stride_px {
                                assert_eq!(
                                    got[ry * stride_px + rx],
                                    Vec4u8(0xCC, 0xCC, 0xCC, 0xCC),
                                    "[{tier_name}] decode_palette_tile clobbered stride padding"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn verify_band_reprow_kernel_guard_pages<K: RowKernel>(kernel: K, tier_name: &str) {
    let mut g_src0 = GuardPageBuf::new(64 * 1024);
    let mut g_src1 = GuardPageBuf::new(64 * 1024);
    let mut g_mask = GuardPageBuf::new(4096);
    let mut g_dst0 = GuardPageBuf::new(64 * 1024);
    let placements = [Placement::FlushEnd, Placement::FlushStart];
    let sub_sg = [17u8, 123u8, 219u8];

    for &tw in &[
        1usize, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 129,
    ] {
        let row_b = tw * 3;
        let r0 = fill_pattern_pixels(tw, 41);
        let mut r1 = r0.clone();
        if tw > 0 {
            r1[tw - 1].1 ^= 0x3C;
            r1[0].3 ^= 0x77;
        }
        let mut r_same_rgb = r0.clone();
        for (i, p) in r_same_rgb.iter_mut().enumerate() {
            p.3 = p.3.wrapping_add((i as u8).wrapping_mul(13).wrapping_add(1));
        }

        let mut bgr_ref = vec![0u8; row_b];
        {
            let p0 = r0.as_ptr();
            // SAFETY: `r0` stays live for this scope.
            let bp = unsafe { BufferPointer::new(&p0, tw) };
            ScalarKernel.bgra_to_subgreen_bgr3_subbg(bp, &mut bgr_ref, sub_sg);
        }

        for &pl in &placements {
            let g0 = g_src0.place_pixels_from(&r0, pl);
            let g1 = g_src1.place_pixels_from(&r1, pl);
            // SAFETY: `g0` and `g1` each hold `tw` initialized pixels.
            unsafe {
                if tw >= 2 {
                    assert_eq!(
                        kernel.scan_sel_s8_row_pair(g0.as_ptr(), g1.as_ptr(), tw),
                        ScalarKernel.scan_sel_s8_row_pair(g0.as_ptr(), g1.as_ptr(), tw),
                        "[{tier_name}] scan_sel_s8_row_pair tw={tw} {pl:?}"
                    );
                }
                assert_eq!(
                    kernel.rows_eq_rgb(g0.as_ptr(), g1.as_ptr(), tw),
                    ScalarKernel.rows_eq_rgb(g0.as_ptr(), g1.as_ptr(), tw),
                    "[{tier_name}] rows_eq_rgb diff tw={tw} {pl:?}"
                );
                assert_eq!(
                    kernel.row_first_diff_x_rgb(g0.as_ptr(), g1.as_ptr(), tw),
                    ScalarKernel.row_first_diff_x_rgb(g0.as_ptr(), g1.as_ptr(), tw),
                    "[{tier_name}] row_first_diff_x_rgb tw={tw} {pl:?}"
                );
                assert_eq!(
                    kernel.row_last_diff_end_rgb(g0.as_ptr(), g1.as_ptr(), tw),
                    ScalarKernel.row_last_diff_end_rgb(g0.as_ptr(), g1.as_ptr(), tw),
                    "[{tier_name}] row_last_diff_end_rgb tw={tw} {pl:?}"
                );
            }

            let g_same = g_src1.place_pixels_from(&r_same_rgb, pl);
            // SAFETY: `g0` and `g_same` each hold `tw` initialized pixels.
            unsafe {
                assert!(kernel.rows_eq_rgb(g0.as_ptr(), g_same.as_ptr(), tw));
                assert_eq!(
                    kernel.row_first_diff_x_rgb(g0.as_ptr(), g_same.as_ptr(), tw),
                    tw as u16
                );
                assert_eq!(
                    kernel.row_last_diff_end_rgb(g0.as_ptr(), g_same.as_ptr(), tw),
                    0
                );
            }

            let p0 = g0.as_ptr();
            // SAFETY: `g0` stays live inside `g_src0` for this scope.
            let bp = unsafe { BufferPointer::new(&p0, tw) };
            let dst_bgr = g_dst0.place_bytes_mut(row_b, pl, 0xCC);
            kernel.bgra_to_subgreen_bgr3_subbg(bp, dst_bgr, sub_sg);
            assert_eq!(
                dst_bgr,
                bgr_ref.as_slice(),
                "[{tier_name}] bgra_to_subgreen_bgr3_subbg tw={tw} {pl:?}"
            );

            for do_stream in [false, true] {
                let stream = do_stream && K::STREAM_ALIGN > 1;
                let (dst_pl, slack) = stream_dst_placement(tw * 4, pl, stream);
                let src_bgr = g_src0.place_bytes_from(&bgr_ref, pl);
                let dst_u = g_dst0.place_pixels_uninit(tw, dst_pl);
                // SAFETY: `src_bgr.len() == tw * 3`, `dst_u.len() == tw`, and
                // `stream_dst_placement` guarantees 64-byte alignment when `stream`.
                unsafe {
                    if stream {
                        kernel.subgreen_bgr3_addbg_to_bgra::<true>(src_bgr, sub_sg, dst_u);
                    } else {
                        kernel.subgreen_bgr3_addbg_to_bgra::<false>(src_bgr, sub_sg, dst_u);
                    }
                }
                kernel.fence_stream();
                if slack > 0 {
                    g_dst0.check_end_slack(slack, "subgreen_bgr3_addbg_to_bgra");
                }
                for (got, exp) in g_dst0.view_pixels(tw, dst_pl).iter().zip(&r0) {
                    assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, 0xFF));
                }
            }
        }
    }

    // `encode_sc_band` + `decode_sc_band` (stateless & dict mode, with & without `tmpl_row`).
    let solid_rgb = [245u8, 246u8, 248u8];
    for &(tw, bh, pad_h, stride_pad) in &[
        (1usize, 1, 1, 0),
        (17, 5, 8, 3),
        (32, 8, 16, 0),
        (65, 13, 16, 5),
        (128, 16, 24, 0),
    ] {
        let stride_px = tw + stride_pad;
        let tmpl = fill_pattern_pixels(tw, 51);
        let mut band = vec![Vec4u8(0xAA, 0xBB, 0xCC, 0xDD); bh * stride_px];
        for ry in 0..bh {
            for rx in 0..tw {
                // Mix blank columns matching `tmpl` / `solid_rgb` and active ink columns.
                band[ry * stride_px + rx] = if rx % 5 == 0 {
                    tmpl[rx]
                } else if rx % 7 == 0 {
                    Vec4u8(solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF)
                } else {
                    Vec4u8(
                        ((rx * 13 + ry * 29) & 0xFF) as u8,
                        ((rx * 17 + ry * 7) & 0xFF) as u8,
                        ((rx * 31 + ry * 11) & 0xFF) as u8,
                        0xFF,
                    )
                };
            }
        }
        let mask_len = tw.div_ceil(8);
        let max_sc_bytes = tw * pad_h * 3;
        for sub_bg in [false, true] {
            for use_tmpl in [false, true] {
                let mut ref_mask = vec![0xFFu8; mask_len];
                let mut ref_sc = vec![0x5Au8; max_sc_bytes];
                // SAFETY: `band` holds `bh` rows at `stride_px`, `tmpl` holds `tw` pixels,
                // and `ref_mask` / `ref_sc` satisfy exact bounds.
                let ref_written = unsafe {
                    let tmpl_ptr = use_tmpl.then_some(tmpl.as_ptr());
                    if sub_bg {
                        ScalarKernel.encode_sc_band::<true>(
                            band.as_ptr(),
                            stride_px,
                            tw,
                            bh,
                            pad_h,
                            tmpl_ptr,
                            solid_rgb,
                            &mut ref_mask,
                            &mut ref_sc,
                        )
                    } else {
                        ScalarKernel.encode_sc_band::<false>(
                            band.as_ptr(),
                            stride_px,
                            tw,
                            bh,
                            pad_h,
                            tmpl_ptr,
                            solid_rgb,
                            &mut ref_mask,
                            &mut ref_sc,
                        )
                    }
                };
                ref_sc.truncate(ref_written);

                for &pl in &placements {
                    let src_g = g_src0.place_pixels_from(&band, pl);
                    let tmpl_g = use_tmpl.then(|| g_src1.place_pixels_from(&tmpl, pl));
                    let mask_g = g_mask.place_bytes_mut(mask_len, pl, 0xFF);
                    let sc_dst = g_dst0.place_bytes_mut(max_sc_bytes, pl, 0xCC);
                    // SAFETY: All guard-page slices satisfy `encode_sc_band` bounds.
                    let written = unsafe {
                        let tmpl_ptr = tmpl_g.map(<[Vec4u8]>::as_ptr);
                        if sub_bg {
                            kernel.encode_sc_band::<true>(
                                src_g.as_ptr(),
                                stride_px,
                                tw,
                                bh,
                                pad_h,
                                tmpl_ptr,
                                solid_rgb,
                                mask_g,
                                sc_dst,
                            )
                        } else {
                            kernel.encode_sc_band::<false>(
                                src_g.as_ptr(),
                                stride_px,
                                tw,
                                bh,
                                pad_h,
                                tmpl_ptr,
                                solid_rgb,
                                mask_g,
                                sc_dst,
                            )
                        }
                    };
                    assert_eq!(written, ref_written);
                    assert_eq!(mask_g, ref_mask.as_slice());
                    assert_eq!(&sc_dst[..written], ref_sc.as_slice());

                    let sc_in = g_src0.place_bytes_from(&ref_sc, pl);
                    let mask_in = g_mask.place_bytes_from(&ref_mask, pl);
                    let tmpl_in = use_tmpl.then(|| g_src1.place_pixels_from(&tmpl, pl));
                    let dst_u = g_dst0.place_pixels_uninit(bh * stride_px, pl);
                    // SAFETY: `sc_in`, `mask_in`, `tmpl_in`, and `dst_u` satisfy `decode_sc_band`.
                    let consumed = unsafe {
                        let tmpl_ptr = tmpl_in.map(<[Vec4u8]>::as_ptr);
                        if sub_bg {
                            kernel.decode_sc_band::<true>(
                                sc_in,
                                mask_in,
                                dst_u.as_mut_ptr(),
                                stride_px,
                                tw,
                                bh,
                                pad_h,
                                tmpl_ptr,
                                solid_rgb,
                            )
                        } else {
                            kernel.decode_sc_band::<false>(
                                sc_in,
                                mask_in,
                                dst_u.as_mut_ptr(),
                                stride_px,
                                tw,
                                bh,
                                pad_h,
                                tmpl_ptr,
                                solid_rgb,
                            )
                        }
                    };
                    assert_eq!(consumed, ref_sc.len());
                    let got = g_dst0.view_pixels(bh * stride_px, pl);
                    for ry in 0..bh {
                        for rx in 0..tw {
                            let exp = band[ry * stride_px + rx];
                            assert_eq!(
                                got[ry * stride_px + rx],
                                Vec4u8(exp.0, exp.1, exp.2, 0xFF),
                                "[{tier_name}] decode_sc_band sub_bg={sub_bg} tmpl={use_tmpl} {tw}x{bh} {pl:?}"
                            );
                        }
                        for rx in tw..stride_px {
                            assert_eq!(
                                got[ry * stride_px + rx],
                                Vec4u8(0xCC, 0xCC, 0xCC, 0xCC),
                                "[{tier_name}] decode_sc_band clobbered stride padding"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn verify_strip_rans_kernel_guard_pages<K: RowKernel>(kernel: K, tier_name: &str) {
    let mut g_src = GuardPageBuf::new(256 * 1024);
    let mut g_dst = GuardPageBuf::new(256 * 1024);
    let mut g_groups = [
        GuardPageBuf::new(128 * 1024),
        GuardPageBuf::new(128 * 1024),
        GuardPageBuf::new(128 * 1024),
        GuardPageBuf::new(128 * 1024),
    ];
    let mut g_esc = GuardPageBuf::new(256 * 1024);
    let mut enc_sc = StripRansEncScratch::new_boxed();
    let mut dec_sc = StripRansDecScratch::new_boxed();
    let placements = [Placement::FlushEnd, Placement::FlushStart];

    for &(tw, th, stride_pad) in &[(32usize, 32, 0), (33, 35, 3), (64, 64, 0), (65, 71, 5)] {
        let stride_px = tw + stride_pad;
        let mut pixels = vec![Vec4u8(0xAA, 0xBB, 0xCC, 0xDD); th * stride_px];
        for y in 0..th {
            for x in 0..tw {
                // Mix smooth gradient + high-contrast escape spikes to exercise both
                // direct rANS symbols and escape-stream SIMD scatter/gather paths.
                let spike = (x * 13 + y * 17) % 11 == 0;
                let g = if spike {
                    ((x * 53 + y * 97) & 0xFF) as u8
                } else {
                    ((x * 2 + y * 3) & 0xFF) as u8
                };
                let b = g.wrapping_add(((x ^ y) & 0x1F) as u8);
                let r = g.wrapping_sub(((x + y * 2) & 0x1F) as u8);
                pixels[y * stride_px + x] = Vec4u8(b, g, r, 0xFF);
            }
        }
        let rect = TileRect {
            x: 0,
            y: 0,
            w: tw as u32,
            h: th as u32,
        };
        let bh = th.div_ceil(BANDS);
        let pw = tw.next_multiple_of(4);

        let wire_ref = {
            let p = pixels.as_ptr();
            // SAFETY: `pixels` stays live for this scope.
            let bp = unsafe { BufferPointer::new(&p, pixels.len()) };
            let img = ImagePointer::new(bp, tw, th, stride_px);
            encode_strip_rans_data_with(ScalarKernel, img, rect, &mut enc_sc)
        };

        for &pl in &placements {
            let src_g = g_src.place_pixels_from(&pixels, pl);
            let sp = src_g.as_ptr();
            // SAFETY: `src_g` stays live inside `g_src` for this scope.
            let bp = unsafe { BufferPointer::new(&sp, src_g.len()) };
            let img = ImagePointer::new(bp, tw, th, stride_px);
            let wire = encode_strip_rans_data_with(kernel, img, rect, &mut enc_sc);
            assert_eq!(
                wire, wire_ref,
                "[{tier_name}] encode_strip_rans_data_with {tw}x{th} pad={stride_pad} {pl:?}"
            );

            // Place EACH of the 4 rANS group streams and the escape stream flush against
            // its own `PROT_NONE` guard page to catch any 1-byte SIMD load over-read.
            let parsed = parse_strip_rans_wire(&wire, bh, pw, &mut dec_sc).unwrap();
            let [g0, g1, g2, g3] = &mut g_groups;
            let gs_guarded: [&[u8]; N_GROUPS] = [
                g0.place_bytes_from(parsed.group_streams[0], pl),
                g1.place_bytes_from(parsed.group_streams[1], pl),
                g2.place_bytes_from(parsed.group_streams[2], pl),
                g3.place_bytes_from(parsed.group_streams[3], pl),
            ];
            let esc_guarded = g_esc.place_bytes_from(parsed.esc_stream, pl);
            kernel
                .strip_rans_decode_channels(
                    bh,
                    pw,
                    parsed.init_states,
                    gs_guarded,
                    esc_guarded,
                    parsed.active_masks,
                    &mut dec_sc,
                )
                .unwrap();

            let can_stream = K::STREAM_ALIGN > 1
                && tw.is_multiple_of(16)
                && th.is_multiple_of(BANDS)
                && (stride_px * 4).is_multiple_of(K::STREAM_ALIGN);
            for stream in [false, can_stream] {
                let (dst_pl, slack) = stream_dst_placement(th * stride_px * 4, pl, stream);
                let dst_u = g_dst.place_pixels_uninit(th * stride_px, dst_pl);
                let view = TileViewMut::from_slice(dst_u, tw, th, stride_px);
                // SAFETY: When `stream` is `true`, `tw % 16 == 0`, `th % 8 == 0`,
                // stride is `STREAM_ALIGN`-aligned, and `stream_dst_placement` aligns row 0.
                unsafe {
                    if stream {
                        kernel.strip_rans_planes_to_bgra::<true>(&dec_sc.planes, 0xFF, view);
                    } else {
                        kernel.strip_rans_planes_to_bgra::<false>(&dec_sc.planes, 0xFF, view);
                    }
                }
                if stream {
                    kernel.fence_stream();
                }
                if slack > 0 {
                    g_dst.check_end_slack(slack, "strip_rans_planes_to_bgra");
                }
                let got = g_dst.view_pixels(th * stride_px, dst_pl);
                for y in 0..th {
                    for x in 0..tw {
                        assert_eq!(
                            got[y * stride_px + x],
                            pixels[y * stride_px + x],
                            "[{tier_name}] strip_rans_planes_to_bgra {tw}x{th} stream={stream} {pl:?}"
                        );
                    }
                    for x in tw..stride_px {
                        assert_eq!(
                            got[y * stride_px + x],
                            Vec4u8(0xCC, 0xCC, 0xCC, 0xCC),
                            "[{tier_name}] strip_rans_planes_to_bgra clobbered stride padding"
                        );
                    }
                }
            }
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
            verify_decode_palette_tile_guard_pages(kernel, self.0);
        }
    }

    // Always test `ScalarKernel` explicitly even when compiled with `-C target-cpu=x86-64-v3`.
    verify_kernel_guard_pages(ScalarKernel, "scalar");
    verify_decode_palette_tile_guard_pages(ScalarKernel, "scalar");

    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());
    for &tier in &tiers {
        if tier.label() != "scalar" {
            tier.dispatch(RunGuardPages(tier.label()));
        }
    }
}

#[test]
fn test_band_reprow_and_strip_rans_guard_page_bounds() {
    struct RunCodecGuardPages(&'static str);

    impl WithRowKernel for RunCodecGuardPages {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            verify_band_reprow_kernel_guard_pages(kernel, self.0);
            verify_strip_rans_kernel_guard_pages(kernel, self.0);
        }
    }

    verify_band_reprow_kernel_guard_pages(ScalarKernel, "scalar");
    verify_strip_rans_kernel_guard_pages(ScalarKernel, "scalar");

    for &tier in &arch::Tier::supported_tiers() {
        if tier.label() != "scalar" {
            tier.dispatch(RunCodecGuardPages(tier.label()));
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode"))]
fn fence_tier(tier: arch::Tier) {
    struct Fence;

    impl WithRowKernel for Fence {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            kernel.fence_stream();
        }
    }

    tier.dispatch(Fence);
}

#[cfg(all(feature = "encode", feature = "decode"))]
#[test]
fn test_band_reprow_and_strip_rans_leaf_roundtrip_guard_pages() {
    let mut comp = ShardingCompressor::new(NonZeroUsize::MIN, 1).unwrap();
    let comp_state = comp.pool.inline_state_mut();
    let mut dec = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let mut g_src = GuardPageBuf::new(256 * 1024);
    let mut g_dst = GuardPageBuf::new(256 * 1024);
    let mut g_wire = GuardPageBuf::new(256 * 1024);
    let placements = [Placement::FlushEnd, Placement::FlushStart];

    // 1. End-to-end `filter_band_reprow_leaf_with` + `unfilter_band_reprow_leaf_with_dict`
    //    covering repeat rows, small `_SC` bands, `BigRow` (> 48 rows), padded stride,
    //    and both `HAS_ALPHA` and `allow_stream` settings.
    let (tw, th, stride_pad) = (64usize, 96usize, 4usize);
    let stride_px = tw + stride_pad;
    let mut frame = vec![Vec4u8(248, 249, 250, 0xFF); th * stride_px];
    for y in 0..th {
        for x in 0..tw {
            let px = if (4..12).contains(&y) && (x % 6) < 2 {
                Vec4u8(20, 24, 30, if x % 3 == 0 { 0xC0 } else { 0xFF })
            } else if (32..86).contains(&y) {
                // 54-row active band (`> BAND_REPROW_BIGROW_MAX_H`) exercising `BigRow`.
                Vec4u8(
                    ((x * 5 + y * 3) & 0xFF) as u8,
                    ((x * 7 + y * 11) & 0xFF) as u8,
                    ((x * 13 + y * 17) & 0xFF) as u8,
                    ((x * 19 + y) & 0xFF) as u8,
                )
            } else {
                Vec4u8(248, 249, 250, 0xFF)
            };
            frame[y * stride_px + x] = px;
        }
    }
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };

    for &tier in &arch::Tier::supported_tiers() {
        for has_alpha in [false, true] {
            for &pl in &placements {
                let src_g = g_src.place_pixels_from(&frame, pl);
                let sp = src_g.as_ptr();
                // SAFETY: `src_g` stays live inside `g_src` for this scope.
                let bp = unsafe { BufferPointer::new(&sp, src_g.len()) };
                let img = ImagePointer::new(bp, tw, th, stride_px);
                let payload = if has_alpha {
                    filter_band_reprow_leaf_with::<ScalarKernel, true>(
                        ScalarKernel,
                        img,
                        rect,
                        false,
                        comp_state,
                    )
                } else {
                    filter_band_reprow_leaf_with::<ScalarKernel, false>(
                        ScalarKernel,
                        img,
                        rect,
                        false,
                        comp_state,
                    )
                };
                let LeafPayload::BandRepRow {
                    is_rep,
                    fallback_bg,
                    color,
                    alpha,
                    ..
                } = payload
                else {
                    panic!("Expected BandRepRow payload.");
                };
                for allow_stream in [false, true] {
                    let dst_u = g_dst.place_pixels_uninit(th * stride_px, pl);
                    let view = TileViewMut::from_slice(dst_u, tw, th, stride_px);
                    let streamed = if has_alpha {
                        unfilter_band_reprow_leaf_with_dict::<true>(
                            tier,
                            allow_stream,
                            &is_rep,
                            fallback_bg,
                            None,
                            &color,
                            &alpha,
                            view,
                            dec.pool.inline_state_mut(),
                        )
                        .unwrap()
                    } else {
                        unfilter_band_reprow_leaf_with_dict::<false>(
                            tier,
                            allow_stream,
                            &is_rep,
                            fallback_bg,
                            None,
                            &color,
                            &alpha,
                            view,
                            dec.pool.inline_state_mut(),
                        )
                        .unwrap()
                    };
                    if streamed {
                        fence_tier(tier);
                    }
                    let got = g_dst.view_pixels(th * stride_px, pl);
                    for y in 0..th {
                        for x in 0..tw {
                            let exp = frame[y * stride_px + x];
                            let exp_a = if has_alpha { exp.3 } else { 0xFF };
                            assert_eq!(got[y * stride_px + x], Vec4u8(exp.0, exp.1, exp.2, exp_a));
                        }
                    }
                }
            }
        }
    }

    // 2. End-to-end `unfilter_strip_rans_leaf` with wire bytes + destination flush
    //    against `PROT_NONE`.
    let mut enc_sc = StripRansEncScratch::new_boxed();
    let (sw, sh) = (64usize, 64usize);
    let sframe = fill_pattern_pixels(sw * sh, 77);
    let srect = TileRect {
        x: 0,
        y: 0,
        w: sw as u32,
        h: sh as u32,
    };
    let wire = {
        let sp = sframe.as_ptr();
        // SAFETY: `sframe` stays live for this scope.
        let bp = unsafe { BufferPointer::new(&sp, sframe.len()) };
        let img = ImagePointer::new(bp, sw, sh, sw);
        encode_strip_rans_data_with(ScalarKernel, img, srect, &mut enc_sc)
    };
    for &tier in &arch::Tier::supported_tiers() {
        for &pl in &placements {
            let wire_g = g_wire.place_bytes_from(&wire, pl);
            for allow_stream in [false, true] {
                let dst_u = g_dst.place_pixels_uninit(sw * sh, pl);
                let view = TileViewMut::from_slice(dst_u, sw, sh, sw);
                let streamed = unfilter_strip_rans_leaf::<false>(
                    tier,
                    allow_stream,
                    wire_g,
                    &AlphaChannel::Omitted,
                    view,
                    dec.pool.inline_state_mut(),
                )
                .unwrap();
                if streamed {
                    fence_tier(tier);
                }
                let got = g_dst.view_pixels(sw * sh, pl);
                for (g, e) in got.iter().zip(&sframe) {
                    assert_eq!(*g, Vec4u8(e.0, e.1, e.2, 0xFF));
                }
            }
        }
    }
}

#[cfg(feature = "decode")]
#[test]
fn test_parallel_scroll_and_frame_region_guard_page_bounds() {
    // 515 px x 360 rows = 741,600 B (> `PARALLEL_SCROLL_MIN_BYTES = 512 KiB`) with
    // non-multiple-of-16 width so both parallel workers and SIMD tails touch exact edges.
    let (w, h) = (515usize, 360usize);
    let stride = w * 4 + 12;
    let frame_bytes = h * stride;
    let base_src = fill_pattern_bytes(frame_bytes, 83);

    let mut g_src = GuardPageBuf::new(frame_bytes);
    let mut g_dst = GuardPageBuf::new(frame_bytes);
    let mut dec = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();
    let placements = [Placement::FlushEnd, Placement::FlushStart];

    // 1. `apply_copy_rect_in_place_parallel` across vertical-up, vertical-down,
    //    horizontal-left, horizontal-right, diagonal-up-left, diagonal-down-right,
    //    and disjoint large rectangles (plus forced streaming via `_with`).
    let copy_cases = [
        // Vertical scroll up (vertical stripes).
        CopyRect {
            src_x: 3,
            src_y: 24,
            dst_x: 3,
            dst_y: 0,
            w: 509,
            h: 336,
        },
        // Vertical scroll down (vertical stripes, reverse order).
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 19,
            w: 515,
            h: 341,
        },
        // Horizontal pan left (`HorizBands`).
        CopyRect {
            src_x: 27,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 488,
            h: 360,
        },
        // Horizontal pan right (`HorizBands`).
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 23,
            dst_y: 0,
            w: 492,
            h: 360,
        },
        // Diagonal pan up-left (`DiagSaveSeams` + `DiagReplayBands`).
        CopyRect {
            src_x: 17,
            src_y: 11,
            dst_x: 0,
            dst_y: 0,
            w: 498,
            h: 349,
        },
        // Diagonal pan down-right (`DiagSaveSeams` + `DiagReplayBands`).
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 13,
            dst_y: 9,
            w: 502,
            h: 351,
        },
        // Disjoint top -> bottom (`DisjointBands`).
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 180,
            w: 515,
            h: 180,
        },
    ];

    for cr in copy_cases {
        let mut expected = base_src.clone();
        apply_copy_rect_in_place(&mut expected, stride, cr);

        for &pl in &placements {
            let buf = g_dst.place_bytes_mut_from(&base_src, pl);
            apply_copy_rect_in_place_parallel(buf, stride, cr, &mut dec);
            assert_eq!(
                buf,
                expected.as_slice(),
                "apply_copy_rect_in_place_parallel {cr:?} {pl:?}"
            );

            // Also explicitly exercise `use_stream = true` on every host-supported tier.
            for &tier in &arch::Tier::supported_tiers() {
                let buf_s = g_dst.place_bytes_mut_from(&base_src, pl);
                apply_copy_rect_in_place_parallel_with(buf_s, stride, cr, &mut dec, tier, true);
                assert_eq!(
                    buf_s,
                    expected.as_slice(),
                    "apply_copy_rect_in_place_parallel_with stream=true tier={} {cr:?} {pl:?}",
                    tier.label()
                );
            }
        }
    }

    // 2. `copy_frame_region_parallel` across `Full`, `Rects`, and `CopyRects`.
    let rects = [
        TileRect {
            x: 0,
            y: 0,
            w: 257,
            h: 360,
        },
        TileRect {
            x: 260,
            y: 15,
            w: 255,
            h: 345,
        },
    ];
    let c_rects = [
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 180,
            w: 515,
            h: 180,
        },
        CopyRect {
            src_x: 5,
            src_y: 180,
            dst_x: 0,
            dst_y: 0,
            w: 510,
            h: 180,
        },
    ];
    let mut exp_rects = vec![0x5Au8; frame_bytes];
    for r in rects {
        for ry in 0..r.h as usize {
            let off = (r.y as usize + ry) * stride + r.x as usize * 4;
            let len = r.w as usize * 4;
            exp_rects[off..off + len].copy_from_slice(&base_src[off..off + len]);
        }
    }
    let mut exp_crects = vec![0x5Au8; frame_bytes];
    for cr in c_rects {
        for ry in 0..cr.h as usize {
            let s = (cr.src_y as usize + ry) * stride + cr.src_x as usize * 4;
            let d = (cr.dst_y as usize + ry) * stride + cr.dst_x as usize * 4;
            let len = cr.w as usize * 4;
            exp_crects[d..d + len].copy_from_slice(&base_src[s..s + len]);
        }
    }

    for &pl in &placements {
        let src_g = g_src.place_bytes_from(&base_src, pl);

        let dst_full = g_dst.place_bytes_mut(frame_bytes, pl, 0x5A);
        let copied_full = copy_frame_region_parallel(
            src_g,
            dst_full,
            frame_bytes,
            stride,
            SlotCopyRegion::Full,
            &mut dec,
        );
        assert_eq!(copied_full, frame_bytes);
        assert_eq!(dst_full, base_src.as_slice());

        let dst_rects = g_dst.place_bytes_mut(frame_bytes, pl, 0x5A);
        let _ = copy_frame_region_parallel(
            src_g,
            dst_rects,
            frame_bytes,
            stride,
            SlotCopyRegion::Rects(&rects),
            &mut dec,
        );
        assert_eq!(dst_rects, exp_rects.as_slice());

        let dst_crects = g_dst.place_bytes_mut(frame_bytes, pl, 0x5A);
        let _ = copy_frame_region_parallel(
            src_g,
            dst_crects,
            frame_bytes,
            stride,
            SlotCopyRegion::CopyRects(&c_rects),
            &mut dec,
        );
        assert_eq!(dst_crects, exp_crects.as_slice());
    }
}

#[cfg(feature = "pure-rust-decode")]
fn build_minimal_abbreviated_jpeg(w: u16, h: u16, subsamp_420: bool) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    let y_samp = if subsamp_420 { 0x22u8 } else { 0x11u8 };
    // SOF0: 8-bit 3-component baseline YCbCr.
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 8]);
    out.extend_from_slice(&h.to_be_bytes());
    out.extend_from_slice(&w.to_be_bytes());
    out.push(3);
    out.extend_from_slice(&[1, y_samp, 0, 2, 0x11, 1, 3, 0x11, 1]);
    // SOS: baseline single scan with Annex K table IDs (0 for Y, 1 for Cb/Cr).
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0,
    ]);
    // All-zero DC/AC Annex K Huffman stream for up to 16x16:
    // - 4:4:4 (4 MCUs x 14 bits = 56 bits = 7 exact bytes)
    // - 4:2:0 (1 MCU  x 32 bits = 32 bits = 4 exact bytes)
    assert!(w <= 16 && h <= 16);
    if subsamp_420 {
        out.extend_from_slice(&[0x28, 0xA2, 0x8A, 0x00]);
    } else {
        out.extend_from_slice(&[0x28, 0x00, 0xA0, 0x02, 0x80, 0x0A, 0x00]);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[cfg(feature = "pure-rust-decode")]
#[test]
fn test_pure_rust_jpeg_decompressor_guard_page_bounds() {
    let mut dec = PureRustJpegDecompressor::new();
    let mut g_in = GuardPageBuf::new(64 * 1024);
    let mut g_out = GuardPageBuf::new(64 * 1024);
    let placements = [Placement::FlushEnd, Placement::FlushStart];

    // 1. Always runs even under `--no-default-features --features decode,pure-rust-decode`.
    let q85 = JpegQuality::new(85).unwrap();
    let q90 = JpegQuality::new(90).unwrap();
    let mut fixtures: Vec<(usize, usize, JpegQuality, Vec<u8>)> = vec![
        (16, 16, q85, build_minimal_abbreviated_jpeg(16, 16, false)),
        (15, 13, q85, build_minimal_abbreviated_jpeg(15, 13, false)),
        (16, 16, q90, build_minimal_abbreviated_jpeg(16, 16, true)),
        (13, 11, q90, build_minimal_abbreviated_jpeg(13, 11, true)),
    ];

    // 2. When `encode` + `jpeg` are enabled, also test real non-flat TurboJPEG
    //    4:4:4 / 4:2:2 / 4:2:0 fixtures across odd and SIMD-wide dimensions.
    #[cfg(all(feature = "encode", feature = "jpeg"))]
    {
        let mut comp = ShardingCompressor::new(NonZeroUsize::MIN, 1).unwrap();
        let state = comp.pool.inline_state_mut();
        for &(w, h, subsamp, optimize_coding) in &[
            (17usize, 19usize, JpegSubsamp::Sub444, false),
            (33, 25, JpegSubsamp::Sub422, true),
            (65, 33, JpegSubsamp::Sub420, false),
        ] {
            let px = fill_pattern_pixels(w * h, w + h);
            let bytes: &[u8] = bytemuck::cast_slice(&px);
            // SAFETY: `bytes` holds `h` initialized rows of `w * 4` bytes.
            let jpeg = unsafe {
                state
                    .compress_jpeg_strided_raw(
                        bytes.as_ptr(),
                        w,
                        w * 4,
                        h,
                        q85,
                        subsamp,
                        optimize_coding,
                        JpegQuantMode::ZeroBias,
                    )
                    .unwrap()
            };
            fixtures.push((w, h, q85, jpeg));
        }
    }

    for (w, h, quality, jpeg) in &fixtures {
        let tight_bytes = w * h * 4;
        let mut ref_tight = vec![0x5Au8; tight_bytes];
        dec.decompress_bgra_into_slice(jpeg, *quality, *w, *h, &mut ref_tight)
            .unwrap();
        assert!(ref_tight.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));

        for &pl in &placements {
            let jpeg_g = g_in.place_bytes_from(jpeg, pl);
            let out_tight = g_out.place_bytes_mut(tight_bytes, pl, 0xCC);
            dec.decompress_bgra_into_slice(jpeg_g, *quality, *w, *h, out_tight)
                .unwrap();
            assert_eq!(out_tight, ref_tight.as_slice());

            for pitch_pad in [0usize, 12usize] {
                let pitch = w * 4 + pitch_pad;
                let strided_bytes = h * pitch;
                let out_strided = g_out.place_bytes_mut(strided_bytes, pl, 0xCC);
                // SAFETY: `out_strided` is writable for `h` rows of `w * 4` bytes at `pitch`.
                unsafe {
                    dec.decompress_bgrx_into(
                        jpeg_g,
                        *quality,
                        *w,
                        *h,
                        out_strided.as_mut_ptr(),
                        pitch,
                    )
                    .unwrap();
                }
                for row in 0..*h {
                    let row_off = row * pitch;
                    assert_eq!(
                        &out_strided[row_off..row_off + w * 4],
                        &ref_tight[row * w * 4..(row + 1) * w * 4]
                    );
                    assert!(
                        out_strided[row_off + w * 4..row_off + pitch]
                            .iter()
                            .all(|&b| b == 0xCC),
                        "PureRustJpegDecompressor clobbered pitch padding on row {row}."
                    );
                }
            }
        }
    }
}

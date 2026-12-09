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

//! 2D tiled pixel filtering, incremental sub-tile diffing, and lossless /
//! opt-in hybrid `TextSafe` TurboJPEG compression/decompression.
//!
//! Pixel buffers are partitioned into `256x256` tiles (with a full-width 1D
//! strip fallback for thin `< 8`-row partial bands so 1-row updates avoid
//! tile-header fragmentation). On incremental commits against a per-surface
//! shadow buffer, a parallel linear horizontal-band SIMD pass skips unchanged
//! `128x128` quadrants, crops small dirty changes (`<= 45%` of quadrant area)
//! to their tight pixel bounding box (with safe intra-tile seam merging and
//! without polluting the tile cache), and coalesces all-full-dirty quadrants
//! back into a `256x256` tile while omitting empty commits completely. Each
//! dirty tile is encoded on
//! a worker thread inside L1/L2 scratch memory as either a single
//! [`TilePayload::Leaf`] or (in [`CompressionMode::Hybrid`] when a splittable
//! tile mixes text and photographic quadrants) a non-recursive
//! [`TilePayload::Split`] of `2..=4` [`SubTile`] leaves:
//! - [`LeafPayload::Solid`] for 1-color tiles,
//! - [`LeafPayload::Palette`] (1/2/4/8 bpp + Zstd) for `<= 256` unique colors,
//! - [`LeafPayload::AosZstd`] using fused 3-byte `SubGreen(B-G, G, R-G)` AoS,
//!   per-row adaptive `{None, Sub, Up, SubUp}` prediction (2 bits/row), a
//!   single Zstd level-1 (`MinMatch(7)`) stream, and an optional separate alpha
//!   plane omitted completely on `Xrgb8888` and opaque `Argb8888` tiles,
//! - [`LeafPayload::Jpeg`] (opt-in hybrid mode only, for non-`TextSafe`
//!   photographic regions `>= 16x16`), with lossless separate alpha on
//!   translucent `Argb8888` tiles.
//!
//! Architecture-specific backends:
//! - `x86`: `cfg`-pruned runtime dispatch across AVX-512 (512-bit), AVX2
//!   (256-bit), SSSE3 (128-bit), and scalar fallback (pruning tiers strictly
//!   below the compile-time target baseline, and folding away runtime dispatch
//!   completely when compiled statically with AVX-512)
//! - `neon`: AArch64 NEON structure load/store (`vld4q`/`vst3q`, `vld3q`/`vst4q`)
//!
//! [`TilePayload::Leaf`]: crate::format::TilePayload::Leaf
//! [`TilePayload::Split`]: crate::format::TilePayload::Split
//! [`CompressionMode::Hybrid`]: crate::format::CompressionMode::Hybrid
//! [`SubTile`]: crate::format::SubTile
//! [`LeafPayload::Solid`]: crate::format::LeafPayload::Solid
//! [`LeafPayload::Palette`]: crate::format::LeafPayload::Palette
//! [`LeafPayload::AosZstd`]: crate::format::LeafPayload::AosZstd
//! [`LeafPayload::Jpeg`]: crate::format::LeafPayload::Jpeg

mod arch;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
mod decode;
#[cfg(feature = "encode")]
mod encode;
pub(crate) mod palette;
mod phase_a;
pub(crate) mod scroll;
#[cfg(test)]
mod tests;
pub mod tile_cache;
pub(crate) mod tile_hash;
pub(crate) mod view;

/// Portable software prefetch hints for strided 2D row traversal across 4 KiB
/// page boundaries.
pub(crate) mod prefetch {
    /// Cache line stride (bytes) for per-row software prefetches.
    const CACHE_LINE_BYTES: usize = 64;

    /// Minimum row stride (bytes) before emitting row-ahead prefetches. Rows
    /// with a smaller stride share 4 KiB pages across adjacent rows where the
    /// hardware stride prefetcher tracks them without software hints.
    pub(crate) const MIN_PAGE_STRIDE_BYTES: usize = 4096;

    /// Row lookahead for Phase B strided shadow-buffer reads (`PREFETCHT0`).
    pub(crate) const PHASE_B_ROW_LOOKAHEAD: usize = 3;

    /// Row lookahead for cold-fill strided source reads (`PREFETCHNTA`).
    pub(crate) const COLD_FILL_ROW_LOOKAHEAD: usize = 2;

    /// Row lookahead for narrow vertical-stripe scroll decode reads (`PREFETCHT0`).
    pub(crate) const SCROLL_DECODE_ROW_LOOKAHEAD: usize = 2;

    #[inline(always)]
    fn read_t0(ptr: *const u8) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: SSE (`prefetcht0`) is baseline on `x86_64`; prefetch never faults or mutates memory.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `prfm pldl1keep` is baseline on AArch64; prefetch never faults, writes memory, or modifies flags.
        unsafe {
            std::arch::asm!(
                "prfm pldl1keep, [{p}]",
                p = in(reg) ptr,
                options(readonly, nostack, preserves_flags),
            );
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
        let _ = ptr;
    }

    #[inline(always)]
    fn read_nta(ptr: *const u8) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: SSE (`prefetchnta`) is baseline on `x86_64`; prefetch never faults or mutates memory.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_NTA }>(
                ptr.cast::<i8>(),
            );
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `prfm pldl1strm` is baseline on AArch64; prefetch never faults, writes memory, or modifies flags.
        unsafe {
            std::arch::asm!(
                "prfm pldl1strm, [{p}]",
                p = in(reg) ptr,
                options(readonly, nostack, preserves_flags),
            );
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
        let _ = ptr;
    }

    /// Prefetches every cache line of `len_bytes` starting at `ptr` into L1d (`T0`).
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len_bytes` bytes.
    #[inline(always)]
    pub(crate) unsafe fn row_t0(ptr: *const u8, len_bytes: usize) {
        for cl in 0..len_bytes.div_ceil(CACHE_LINE_BYTES) {
            // SAFETY: `cl * CACHE_LINE_BYTES < len_bytes`, caller guarantees `ptr` is valid for `len_bytes`.
            read_t0(unsafe { ptr.add(cl * CACHE_LINE_BYTES) });
        }
    }

    /// Prefetches every cache line of `len_bytes` starting at `ptr` with a
    /// non-temporal read hint (`NTA`) so single-use source rows avoid polluting L2/L3.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len_bytes` bytes.
    #[inline(always)]
    pub(crate) unsafe fn row_nta(ptr: *const u8, len_bytes: usize) {
        for cl in 0..len_bytes.div_ceil(CACHE_LINE_BYTES) {
            // SAFETY: `cl * CACHE_LINE_BYTES < len_bytes`, caller guarantees `ptr` is valid for `len_bytes`.
            read_nta(unsafe { ptr.add(cl * CACHE_LINE_BYTES) });
        }
    }
}

use std::mem::MaybeUninit;

#[cfg(test)]
pub(crate) use arch::ScalarKernel;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::TileDecodeCapture;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_and_unfilter;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_and_unfilter_streaming;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_and_unfilter_streaming_with_stride;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_and_unfilter_streaming_with_stride_and_overlay;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_and_unfilter_streaming_with_stride_observed;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_and_unfilter_tiles_with_stride;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_cache_puts_only;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::decompress_cache_puts_only_tiles;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use decode::resolve_cache_hits_and_commit_with_stride;
#[cfg(feature = "encode")]
pub use encode::EncodeFrameStats;
#[cfg(feature = "encode")]
pub use encode::IncrementalFrameResult;
#[cfg(feature = "encode")]
pub use encode::encode_prepared_frame;
#[cfg(feature = "encode")]
pub use encode::encode_prepared_frame_with_stats;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress_full_streaming;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress_incremental_streaming;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress_incremental_streaming_with_hints;
#[cfg(feature = "encode")]
pub use phase_a::FullSnapshot;
#[cfg(feature = "encode")]
pub use phase_a::IncrementalSnapshot;
#[cfg(feature = "encode")]
pub use phase_a::IncrementalSnapshotOutcome;
pub use phase_a::MIN_DORMANT_COMPRESS_BYTES;
#[cfg(feature = "encode")]
pub use phase_a::PreparedFrame;
pub use phase_a::ShadowBuffer;
pub use phase_a::compute_partial_row_bands;
#[cfg(feature = "encode")]
pub use phase_a::finalize_full_frame;
#[cfg(feature = "encode")]
pub use phase_a::finalize_incremental_frame;
pub use phase_a::merge_row_bands;
#[cfg(feature = "encode")]
pub use phase_a::prepare_shadow_full_frame;
#[cfg(feature = "encode")]
pub use phase_a::prepare_shadow_refresh_frame;
#[cfg(feature = "encode")]
pub use phase_a::prepare_shadow_region_frame;
#[cfg(feature = "encode")]
pub use phase_a::snapshot_full_frame;
#[cfg(feature = "encode")]
pub use phase_a::snapshot_incremental_frame;
pub use scroll::FrameHints;
pub use scroll::SlotCopyRegion;
pub use scroll::TranslationHint;
pub use scroll::apply_copy_rect_in_place;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use scroll::apply_copy_rect_in_place_parallel;
pub use scroll::apply_copy_rects_in_place;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use scroll::apply_copy_rects_in_place_parallel;
#[cfg(any(feature = "decode", feature = "pure-rust-decode"))]
pub use scroll::copy_frame_region_parallel;
pub use scroll::detect_copy_rects;
pub use scroll::detect_copy_rects_with_hints;
pub use tile_cache::ClientTileCache;
pub use tile_cache::LOSSY_MASK_BOTTOM_LEFT;
pub use tile_cache::LOSSY_MASK_BOTTOM_RIGHT;
pub use tile_cache::LOSSY_MASK_FULL;
pub use tile_cache::LOSSY_MASK_SPLIT;
pub use tile_cache::LOSSY_MASK_TOP_LEFT;
pub use tile_cache::LOSSY_MASK_TOP_RIGHT;
pub use tile_cache::ServerTileCache;
pub use tile_cache::quadrant_region;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::MgState;
use crate::filtering::palette::MgSuffix;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::QuadBbox;
use crate::filtering::tile_cache::SlotScans;
use crate::format::CopyRect;
pub use crate::format::TileOverlayKind;
pub use crate::format::TileOverlaySpan;
pub use crate::format::ValidatedTileStream;
pub use crate::format::header_wire_bytes;
pub use crate::format::padded_shm_stride;
pub use crate::format::padded_stride_bytes;
pub use crate::format::tile_wire_bytes;
pub use crate::format::validate_raw_buffer_header;
use crate::vec4u8::Vec4u8;

/// Minimum band height (rows) to partition into `256x256` 2D tiles. Bands
/// thinner than 8 rows fall back to full-width 1D strips (capped at
/// `TILE_PIXELS`) to avoid shattering 1-row updates into many tiny tile headers.
pub(crate) const MIN_2D_BAND_HEIGHT: u32 = 8;

/// Architecture-specific Phase-A diff, streaming copy, and scroll-detection
/// kernels operating on exact-length slices (no slack bytes required).
///
/// Implementors are zero-sized capability tokens (`Copy`) whose construction
/// witnesses that the target CPU supports the corresponding ISA extension;
/// x86 SIMD kernels are private to [`arch`] and constructed only inside
/// runtime-verified `#[target_feature]` dispatch trampolines.
pub(crate) trait RowDiffKernel: Copy {
    const STREAM_ALIGN: usize;

    fn fence_stream(self);

    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to `Self::STREAM_ALIGN`.
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8);

    /// Copies `src` into `dst` using non-temporal streaming stores bypassing
    /// L2/L3 cache (preventing RFO traffic on `wl_shm` output buffers).
    ///
    /// # Safety
    /// Caller must guarantee `src.len() == dst.len()`. When `Self::STREAM_ALIGN > 1`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(Self::STREAM_ALIGN)` and
    /// `dst.len().is_multiple_of(16)` must hold.
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]);

    /// Copies `len` non-overlapping bytes from `src` to `dst` using
    /// cache-line-aligned non-temporal streaming stores on the interior (and
    /// regular stores on unaligned head/tail bytes). Caller must execute
    /// [`Self::fence_stream`] once after all streaming copies complete.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes, `dst` must be writable for `len`
    /// bytes, and `[src, src + len)` must not overlap `[dst, dst + len)`.
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize);

    /// Compares `src` (via [`BufferPointer`], never creating `&[u8]` over
    /// `wl_shm`) against `shadow` pixel-by-pixel (`BGRA` when `HAS_ALPHA`, or
    /// ignoring byte 3 when `!HAS_ALPHA`). Returns `None` without writing
    /// `shadow` when all pixels match; otherwise updates every differing pixel
    /// in `shadow` from `src` and returns `Some((first_diff_x, last_diff_x_exclusive))`
    /// spanning all differing pixel indices in `0..src.len()`.
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)>;

    /// Copies `n_px` 4-byte pixels from `src` into (possibly uninitialized)
    /// `dst`, checking in-register whether every canonical pixel equals
    /// `first_word` (with byte 3 normalized to `0xFF` when `!HAS_ALPHA`) and
    /// (when `HAS_ALPHA`) whether every pixel has alpha byte `0xFF`.
    ///
    /// Returns `(row_matches_first, row_all_opaque)`.
    ///
    /// # Safety
    /// `src` must be readable for `n_px * 4` bytes, `dst` must be writable for
    /// `n_px * 4` bytes, and `src` and `dst` must not overlap.
    unsafe fn copy_and_scan_row<const HAS_ALPHA: bool>(
        self,
        src: *const u8,
        dst: *mut u8,
        n_px: usize,
        first_word: u32,
    ) -> (bool, bool);

    /// Zero-hash Tier-0 16-pixel (`64 B`) scroll strip activity probe.
    ///
    /// Reads `curr` strictly once through raw loads (TOCTOU-safe over `wl_shm`)
    /// and compares against `prev` (`BGRA` when `HAS_ALPHA`, ignoring byte 3
    /// when `!HAS_ALPHA`). Returns `None` when all 16 pixels match `prev`, or
    /// `Some(non_uniform)` when at least one pixel differs (`non_uniform` is
    /// `true` iff the 16 canonical `curr` pixels are not all identical).
    ///
    /// # Safety
    /// `curr` and `prev` must each be readable for at least 16 `Vec4u8` pixels.
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool>;

    /// Phase-1b 16-pixel (`64 B`) `curr` scroll strip probe returning
    /// `(changed, Option<hash>)`.
    ///
    /// Reads `curr` strictly once (TOCTOU-safe over `wl_shm`). Returns
    /// `(false, None)` when all 16 pixels match `prev`, `(true, None)` when
    /// changed but uniform, or `(true, Some(hash))` with the canonical 64-bit
    /// strip hash matching [`Self::hash_prev_strip_non_uniform`].
    ///
    /// # Safety
    /// `curr` and `prev` must each be readable for at least 16 `Vec4u8` pixels.
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>);

    /// Phase-1b 16-pixel (`64 B`) `prev` scroll strip probe returning `None` on
    /// uniform solid-color strips and `Some(hash)` otherwise, producing the
    /// exact same 64-bit hash as [`Self::probe_curr_strip_hash`] across all tiers.
    ///
    /// # Safety
    /// `prev` must be readable for at least 16 `Vec4u8` pixels.
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64>;

    /// Phase-2a 16-pixel (`64 B`) scroll strip match score comparing `curr`
    /// (`dst_y`) against `prev_src` (`src_y`) and `prev_dst` (`dst_y`).
    ///
    /// Reads `curr` strictly once (TOCTOU-safe). Returns `3` when `>= 12/16`
    /// pixels match `prev_src` and at least one matching pixel differs from
    /// `prev_dst`, `0` when `>= 12/16` match `prev_src` with zero moved pixels,
    /// and `-4` otherwise.
    ///
    /// # Safety
    /// `curr`, `prev_src`, and `prev_dst` must each be readable for at least 16
    /// `Vec4u8` pixels.
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32;

    /// Runs multi-stage 2D copy-rect detection out-of-line from Tier 0 so
    /// unchanged frames never allocate hash tables or trigger stack probes.
    #[inline(never)]
    fn detect_copy_rects_after_tier0<const HAS_ALPHA: bool>(
        self,
        curr: view::ImagePointer<'_, Vec4u8>,
        prev: &[Vec4u8],
        band_y0: usize,
        band_y1: usize,
        grid: &scroll::Tier0Grid,
        hints: &scroll::FrameHints,
        out: &mut Vec<CopyRect>,
    ) {
        scroll::detect_copy_rects_after_tier0_with::<Self, HAS_ALPHA>(
            self, curr, prev, band_y0, band_y1, grid, hints, out,
        );
    }

    /// Scans a horizontal `<= 128`-row 2D sub-band linearly row-by-row.
    ///
    /// # Safety
    /// Rows `[y0, y1)` must be strictly in-bounds within `shadow` and disjoint
    /// from all rows concurrently accessed by other threads.
    #[inline(always)]
    unsafe fn diff_and_update_row_band_2d<const HAS_ALPHA: bool>(self, ctx: &ActiveRowBandCtx<'_>) {
        // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
        unsafe {
            phase_a::diff_and_update_row_band_2d_with::<Self, HAS_ALPHA>(self, ctx);
        }
    }

    /// Finishes a `RowBand2D` from trigger row `trigger_y` through `ctx.y1`
    /// once at least one quadrant has either escalated to `bbox.full` or
    /// crossed `CROP_CACHE_LOOKUP_MIN_PIXELS`.
    ///
    /// # Safety
    /// Rows `[ctx.y0, ctx.y1)` must be strictly in-bounds within `ctx.shadow`
    /// and exclusively owned by this worker, with rows `[ctx.y0, trigger_y]`
    /// already updated in `ctx.shadow`.
    #[inline(always)]
    unsafe fn finish_active_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        qx_bboxes: &mut [QuadBbox],
        trigger_y: usize,
        full_count: usize,
    ) {
        // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
        unsafe {
            phase_a::finish_active_row_band_2d_with::<Self, HAS_ALPHA>(
                self, ctx, qx_bboxes, trigger_y, full_count,
            );
        }
    }

    /// Screens a grid-aligned `RowBand2D` against `prev_hashes` by hashing only
    /// `ctx.data` (`wl_shm`), diffing mismatched quadrants immediately while
    /// L2-hot and bailing out to [`Self::diff_and_update_row_band_2d`] once
    /// more than [`phase_a::SCREEN_MAX_MISMATCHES`] quadrants differ. Returns `true` iff
    /// every entry in `prev_hashes` matches finalized `ctx.shadow` upon return.
    ///
    /// # Safety
    /// Rows `[ctx.y0, ctx.y1)` must be strictly in-bounds within `ctx.shadow`
    /// and exclusively owned by this worker, `ctx.slot_scans` must match
    /// `scans`, and `prev_hashes.len() == ctx.dirty_slots.len()`.
    #[inline(always)]
    unsafe fn screen_and_diff_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        scans: &SlotScans,
        prev_hashes: &mut [tile_hash::TileHash],
    ) -> bool {
        // SAFETY: Caller upholds disjoint-row shadow bounds and hash-slice invariants.
        unsafe {
            phase_a::screen_and_diff_row_band_2d_with::<Self, HAS_ALPHA>(
                self,
                ctx,
                scans,
                prev_hashes,
            )
        }
    }
}

/// Architecture-specific AoS `SubGreen` BGR3 / alpha filtering and unfiltering
/// row kernels.
pub(crate) trait AosKernel: Copy {
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    );

    /// Computes `(sad(cur), sad(Sub3(cur)))` in one read pass while writing
    /// `Sub3(cur)` into `dst` (for row 0, where only `None` and `Sub` are valid).
    fn row_sub3_forward_and_sads(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64);

    /// Computes `[sad(None), sad(Sub), sad(Up), sad(SubUp)]` in a single read
    /// pass over `(cur, prev)` while speculatively writing `Up(cur, prev)` into
    /// `dst_up` (skipping a second pass whenever `Up` wins).
    fn row_up_forward_and_sads_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4];

    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]);

    /// Applies `Sub3` (`buf[j] -= buf[j - 3]`) in place; applied to `dst_up`
    /// from [`Self::row_up_forward_and_sads_all4`] to materialize `SubUp`
    /// without re-reading `cur` or `prev`.
    fn row_sub3_forward_in_place(self, buf: &mut [u8]);

    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]);

    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]);

    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]);

    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to
    /// [`RowDiffKernel::STREAM_ALIGN`].
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Fuses `Up` inverse prediction (`dec = filt_bgr + prev_bgr`) with
    /// `SubGreen` BGR3 -> BGRA unpacking in a single register pass. When
    /// `WRITE_DEC` is `true`, stores `dec` into `cur_dec` for subsequent rows;
    /// when `false`, skips writing `cur_dec` completely.
    ///
    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to
    /// [`RowDiffKernel::STREAM_ALIGN`].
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
    );

    /// Replaces byte 3 of each `BGRX` pixel in `src` with either `const_alpha`
    /// (when `CONST_ALPHA` is `true`) or `alpha_row[i]` (when `CONST_ALPHA` is
    /// `false`), writing the resulting `BGRA` pixels into `dst`.
    ///
    /// # Safety
    /// Caller must guarantee `src.len() == dst.len()` and
    /// `CONST_ALPHA || alpha_row.len() == dst.len()`. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)` must hold.
    unsafe fn merge_bgrx_alpha_row<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src: &[Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Replaces byte 3 of each initialized `BGRX` pixel in `pixels` in place
    /// with either `const_alpha` (when `CONST_ALPHA` is `true`) or
    /// `alpha_row[i]` (when `CONST_ALPHA` is `false`).
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    );

    fn is_constant_plane(self, data: &[u8]) -> Option<u8>;

    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]);

    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]);

    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]);
}

/// Architecture-specific palette bitpacking/validation/decoding and hybrid
/// text-classification kernels.
pub(crate) trait PaletteKernel: Copy {
    /// Validates that every active palette index in `packed` is `< n_colors`
    /// (`2..=256`). Trailing padding bits in any partial final byte must
    /// already have been verified zero by the caller.
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool;

    /// Bitpacks `indices` (each element in `0..n_colors`) into `packed` for
    /// `n_colors` (`1..=256`), zero-filling any trailing padding bits and
    /// returning the number of packed bytes written.
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize;

    /// Decodes one 1-bpp (`2`-color) palette row (`dst.len()` pixels) starting
    /// at pixel offset `idx_pos` in `packed`.
    ///
    /// # Safety
    /// `packed` must contain at least `(idx_pos + dst.len()).div_ceil(8)` bytes.
    /// When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`,
    /// `dst.len().is_multiple_of(16)`, and `idx_pos.is_multiple_of(8)` must hold.
    unsafe fn decode_palette_1bpp_row<const STREAM: bool>(
        self,
        c0: Vec4u8,
        c1: Vec4u8,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Decodes one 2-bpp (`3..=4`-color) palette row (`dst.len()` pixels)
    /// starting at pixel offset `idx_pos` in `packed`.
    ///
    /// # Safety
    /// `packed` must contain at least `(idx_pos + dst.len()).div_ceil(4)` bytes.
    /// When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`,
    /// `dst.len().is_multiple_of(16)`, and `idx_pos.is_multiple_of(4)` must hold.
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Decodes one 4-bpp (`5..=16`-color) palette row (`dst.len()` pixels)
    /// starting at pixel offset `idx_pos` in `packed`.
    ///
    /// # Safety
    /// `packed` must contain at least `(idx_pos + dst.len()).div_ceil(2)` bytes.
    /// When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`,
    /// `dst.len().is_multiple_of(16)`, and `idx_pos.is_multiple_of(2)` must hold.
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Decodes one 8-bpp (`17..=256`-color) palette row (`dst.len()` pixels)
    /// from `packed_row` (`packed_row.len() == dst.len()`), where each `lut[i]`
    /// holds `[b, g, r, a]` in native-endian `u32` byte order.
    ///
    /// # Safety
    /// `packed_row.len() == dst.len()` must hold. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`
    /// and `dst.len().is_multiple_of(16)` must hold.
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Counts `(smooth_cnt, sharp_cnt, edge_runs)` across the `tw - 1`
    /// horizontal adjacent pixel pairs in `row_ptr[..tw]` (`tw >= 2`), where
    /// each pair's RGB delta is `max(|dB|, |dG|, |dR|)` (ignoring byte 3),
    /// `smooth` is `<= BIMODAL_SMOOTH_MAX_DELTA`, `sharp` is
    /// `>= BIMODAL_SHARP_MIN_DELTA`, and `edge_runs` counts maximal contiguous
    /// runs of sharp pairs (`sharp[x] && !sharp[x - 1]`).
    ///
    /// # Safety
    /// `row_ptr` must be valid for `tw` `Vec4u8` reads (`tw >= 2`).
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize);

    /// Runs the 2-slot Misra-Gries Pass-1 suffix scan over `suffix`
    /// (`(ovf_ry, ovf_x)..end`), returning `true` on early exit when a color is
    /// proven to reach `threshold` and otherwise updating `state` in place.
    ///
    /// # Safety
    /// Caller must uphold [`palette::mg_pass1_scalar`] preconditions on `suffix`.
    #[inline(always)]
    unsafe fn misra_gries_pass1(
        self,
        suffix: MgSuffix<'_>,
        threshold: usize,
        state: &mut MgState,
    ) -> bool {
        // SAFETY: Caller upholds `palette::mg_pass1_scalar` preconditions on `suffix`.
        unsafe { palette::mg_pass1_scalar(suffix, threshold, state) }
    }
}

/// Complete architecture-specific row kernel bundle used by generic
/// [`arch::Tier`] dispatch.
pub(crate) trait RowKernel: RowDiffKernel + AosKernel + PaletteKernel {}

impl<T: RowDiffKernel + AosKernel + PaletteKernel> RowKernel for T {}

/// Selects the minimum-SAD row predictor (`0=None, 1=Sub, 2=Up, 3=SubUp`) for
/// `cur_raw` (using `prev_raw` when `ry > 0`), writes the winning filtered
/// bytes into `filt_row`, and returns `(predictor_tag, winning_sad)`.
#[cfg(any(feature = "encode", test))]
#[inline(always)]
pub(crate) fn select_and_filter_row_with_sad<K: AosKernel>(
    kernel: K,
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
) -> (u8, u64) {
    if ry == 0 {
        let (cost_none, cost_sub) = kernel.row_sub3_forward_and_sads(cur_raw, filt_row);
        if cost_sub < cost_none {
            return (1, cost_sub);
        }
        filt_row.copy_from_slice(cur_raw);
        return (0, cost_none);
    }

    let [cost_none, cost_sub, cost_up, cost_su] =
        kernel.row_up_forward_and_sads_all4(cur_raw, prev_raw, filt_row);
    let mut best_p = 0u8;
    let mut best_cost = cost_none;
    if cost_sub < best_cost {
        best_cost = cost_sub;
        best_p = 1;
    }
    if cost_up < best_cost {
        best_cost = cost_up;
        best_p = 2;
    }
    if cost_su < best_cost {
        best_cost = cost_su;
        best_p = 3;
    }
    match best_p {
        0 => filt_row.copy_from_slice(cur_raw),
        1 => kernel.row_sub3_forward(cur_raw, filt_row),
        2 => {},
        _ => kernel.row_sub3_forward_in_place(filt_row),
    }
    (best_p, best_cost)
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn select_and_filter_row<K: AosKernel>(
    kernel: K,
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
) -> u8 {
    select_and_filter_row_with_sad(kernel, ry, cur_raw, prev_raw, filt_row).0
}

/// Ensures `buf` has length at least `needed` without shrinking existing capacity.
#[cfg(any(feature = "encode", feature = "decode", feature = "pure-rust-decode"))]
#[inline]
pub(crate) fn ensure_len(buf: &mut Vec<u8>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0);
    }
}

/// Returns the active runtime SIMD and hardware-AES acceleration tier on this
/// host (for example `"avx512+vaes"`, `"avx2+aes"`, `"neon+aes"`, or
/// `"scalar"`).
pub fn detected_simd_tier() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let base = arch::Tier::detect().label();
        if tile_hash::has_hw_vaes() {
            match base {
                "avx512" => "avx512+vaes",
                "avx2" => "avx2+vaes",
                "ssse3" => "ssse3+vaes",
                _ => "scalar+vaes",
            }
        } else if tile_hash::has_hw_aes() {
            match base {
                "avx512" => "avx512+aes",
                "avx2" => "avx2+aes",
                "ssse3" => "ssse3+aes",
                _ => "scalar+aes",
            }
        } else {
            base
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let base = arch::Tier::detect().label();
        if tile_hash::has_hw_aes() {
            "neon+aes"
        } else {
            base
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        arch::Tier::detect().label()
    }
}
